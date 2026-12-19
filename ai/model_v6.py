# -*- coding: utf-8 -*-
"""HexNetV6: Compact KataHex-style Residual Network with Global Pooling and Aux Ownership Head.

Completely isolated from ``model_v5.py`` (``HexNetV5`` / ``3x11x11-v1``).
"""
import torch
from torch import nn
import torch.nn.functional as F

from hex_board import COLS, ROWS
from ai.encode_v6 import ENCODING_VERSION_V6, NUM_PLANES_V6

MODEL_NAME_V6 = "HexNetV6"
MODEL_VERSION_V6 = "6.0.0"
POLICY_SIZE = ROWS * COLS


class HexConv2d(nn.Conv2d):
    """3x3 convolution masked strictly to the 6 true hex neighbors + self.

    In board[r][q] with offsets [(-1,0),(1,0),(0,-1),(0,1),(-1,1),(1,-1)],
    the two unused 3x3 corners are (dr=-1, dc=-1) [0,0] and (dr=+1, dc=+1) [2,2].
    """

    def __init__(self, in_ch, out_ch, bias=False):
        super().__init__(in_ch, out_ch, kernel_size=3, padding=1, bias=bias)
        mask = torch.ones((1, 1, 3, 3), dtype=torch.float32)
        mask[0, 0, 0, 0] = 0.0
        mask[0, 0, 2, 2] = 0.0
        self.register_buffer("hex_mask", mask)

    def fuse_hex_mask_for_eval(self):
        """Zero unused 3x3 corners in-place once for pure inference (avoids per-batch weight*mask)."""
        with torch.no_grad():
            self.weight.mul_(self.hex_mask)
        self._eval_mask_fused = True

    def train(self, mode=True):
        if mode:
            self._eval_mask_fused = False
        return super().train(mode)

    def forward(self, x):
        if not self.training and getattr(self, "_eval_mask_fused", False):
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)
        return F.conv2d(x, self.weight * self.hex_mask, self.bias, self.stride, self.padding)


class GPoolResBlock(nn.Module):
    """Residual block with optional KataGo-style Global Pooling branch."""

    def __init__(self, channels, use_gpool=False):
        super().__init__()
        self.use_gpool = use_gpool
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = HexConv2d(channels, channels, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = HexConv2d(channels, channels, bias=False)
        if use_gpool:
            self.gp_fc = nn.Linear(channels * 2, channels)
            self.gp_bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = self.conv1(F.relu(self.bn1(x), inplace=True))
        if self.use_gpool:
            g_mean = h.mean(dim=(2, 3))
            g_max = h.amax(dim=(2, 3))
            g = self.gp_fc(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
            if self.training:
                h = h + self.gp_bn(g.expand_as(h))
            else:
                h = h + self.gp_bn(g)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return x + h


class HexNetV6(nn.Module):
    """Input: ``[B, 12, 11, 11]`` -> ``(policy_logits [B, 121], value [B], ownership_logits [B, 121])``."""

    def __init__(self, channels=96, num_blocks=8, in_planes=NUM_PLANES_V6):
        super().__init__()
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.in_planes = int(in_planes)

        self.stem_conv = HexConv2d(self.in_planes, self.channels, bias=False)
        self.stem_bn = nn.BatchNorm2d(self.channels)

        blocks = []
        for i in range(self.num_blocks):
            blocks.append(GPoolResBlock(self.channels, use_gpool=(i % 3 == 2)))
        self.trunk = nn.Sequential(*blocks)
        self.trunk_bn = nn.BatchNorm2d(self.channels)

        # 1x1 Policy head (zero Flatten bottleneck, fully spatial)
        self.policy_head = nn.Sequential(
            nn.Conv2d(self.channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1, bias=True),
        )

        # Auxiliary cell-ownership head (121x denser supervision than value alone)
        self.ownership_head = nn.Sequential(
            nn.Conv2d(self.channels, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )

        # Global-pooled Value head
        self.value_fc1 = nn.Linear(self.channels * 2, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        h = F.relu(self.trunk_bn(self.trunk(h)), inplace=True)

        policy_logits = self.policy_head(h).flatten(1)
        ownership_logits = self.ownership_head(h).flatten(1)

        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        v = F.relu(self.value_fc1(torch.cat([g_mean, g_max], dim=1)), inplace=True)
        value = torch.tanh(self.value_fc2(v)).squeeze(1)
        return policy_logits, value, ownership_logits

    def forward_search(self, x):
        """Fast inference forward returning only (policy_logits, value) for PUCT leaf eval."""
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        h = F.relu(self.trunk_bn(self.trunk(h)), inplace=True)

        policy_logits = self.policy_head(h).flatten(1)
        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        v = F.relu(self.value_fc1(torch.cat([g_mean, g_max], dim=1)), inplace=True)
        value = torch.tanh(self.value_fc2(v)).squeeze(1)
        return policy_logits, value

    def fuse_eval_layers(self):
        """In-place eval-only fusion: HexConv2d masks + post-conv/linear BatchNorms."""
        self.eval()
        for mod in self.modules():
            fuser = getattr(mod, "fuse_hex_mask_for_eval", None)
            if callable(fuser):
                fuser()
        with torch.no_grad():
            if isinstance(self.stem_bn, nn.BatchNorm2d):
                _fuse_conv_bn_inplace(self.stem_conv, self.stem_bn)
                self.stem_bn = nn.Identity()
            if isinstance(self.policy_head[1], nn.BatchNorm2d):
                _fuse_conv_bn_inplace(self.policy_head[0], self.policy_head[1])
                self.policy_head[1] = nn.Identity()
            if isinstance(self.ownership_head[1], nn.BatchNorm2d):
                _fuse_conv_bn_inplace(self.ownership_head[0], self.ownership_head[1])
                self.ownership_head[1] = nn.Identity()
            for blk in self.trunk:
                if getattr(blk, "use_gpool", False) and isinstance(blk.gp_bn, nn.BatchNorm2d):
                    _fuse_linear_bn_inplace(blk.gp_fc, blk.gp_bn)
                    blk.gp_bn = nn.Identity()


def _fuse_conv_bn_inplace(conv, bn):
    """Fold eval BatchNorm2d into preceding Conv2d/HexConv2d without losing zeroed hex corners."""
    inv_std = torch.rsqrt(bn.running_var + bn.eps)
    scale = bn.weight * inv_std
    conv.weight.mul_(scale.reshape(-1, 1, 1, 1))
    bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused_bias = (bias - bn.running_mean) * scale + bn.bias
    conv.bias = nn.Parameter(fused_bias)


def _fuse_linear_bn_inplace(linear, bn):
    """Fold eval BatchNorm2d (applied to [B, C, 1, 1]) into preceding Linear layer."""
    inv_std = torch.rsqrt(bn.running_var + bn.eps)
    scale = bn.weight * inv_std
    linear.weight.mul_(scale.reshape(-1, 1))
    bias = linear.bias if linear.bias is not None else torch.zeros_like(bn.running_mean)
    fused_bias = (bias - bn.running_mean) * scale + bn.bias
    linear.bias = nn.Parameter(fused_bias)


def model_metadata_v6(channels=96, num_blocks=8):
    return {
        "model_name": MODEL_NAME_V6,
        "model_version": MODEL_VERSION_V6,
        "encoding_version": ENCODING_VERSION_V6,
        "in_planes": NUM_PLANES_V6,
        "channels": int(channels),
        "num_blocks": int(num_blocks),
        "policy_size": POLICY_SIZE,
    }
