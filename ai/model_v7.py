# -*- coding: utf-8 -*-
"""HexNetV7: KataHex-grade 10x128 Residual Network with GPool-SE & 5 Multi-Task Heads.

Physically isolated from ``model_v5.py`` (``3x11x11-v1``) and ``model_v6.py`` (``12x11x11-v1``).
Input:  ``[B, 16, 11, 11]`` (C11 canonical 16-plane representation: ``16x11x11-v1``).
Output: ``(policy_logits [B, 121], value [B], ownership_logits [B, 121],
          opp_policy_logits [B, 121], moves_left [B])``.
"""
import torch
from torch import nn
import torch.nn.functional as F

from hex_board import COLS, ROWS
from ai.model_v6 import HexConv2d, _fuse_conv_bn_inplace, _fuse_linear_bn_inplace

MODEL_NAME_V7 = "HexNetV7"
MODEL_VERSION_V7 = "7.0.0"
ENCODING_VERSION_V7 = "16x11x11-v1"
NUM_PLANES_V7 = 16
POLICY_SIZE = ROWS * COLS


class GPoolSEResBlock(nn.Module):
    """Pre-activation Hex residual block with KataGo Global Pooling + Squeeze-Excitation."""

    def __init__(self, channels, use_gpool=False):
        super().__init__()
        self.use_gpool = use_gpool
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = HexConv2d(channels, channels, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = HexConv2d(channels, channels, bias=False)
        if use_gpool:
            self.gp_fc1 = nn.Linear(channels * 2, channels)
            self.gp_bn = nn.BatchNorm2d(channels)
            self.se_fc1 = nn.Linear(channels, channels // 4)
            self.se_fc2 = nn.Linear(channels // 4, channels)

    def forward(self, x):
        h = self.conv1(F.relu(self.bn1(x), inplace=True))
        if self.use_gpool:
            g_mean = h.mean(dim=(2, 3))
            g_max = h.amax(dim=(2, 3))
            g = self.gp_fc1(torch.cat([g_mean, g_max], dim=1)).unsqueeze(-1).unsqueeze(-1)
            if self.training:
                h = h + self.gp_bn(g.expand_as(h))
            else:
                h = h + self.gp_bn(g)
            se = torch.sigmoid(self.se_fc2(F.relu(self.se_fc1(g_mean), inplace=True))).unsqueeze(-1).unsqueeze(-1)
            h = h * se
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return x + h


class HexNetV7(nn.Module):
    """10-block x 128-ch Hex residual network (~3.5M params) with 5 KataHex heads."""

    def __init__(self, channels=128, num_blocks=10, in_planes=NUM_PLANES_V7):
        super().__init__()
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)
        self.in_planes = int(in_planes)

        self.stem_conv = HexConv2d(self.in_planes, self.channels, bias=False)
        self.stem_bn = nn.BatchNorm2d(self.channels)

        blocks = [
            GPoolSEResBlock(self.channels, use_gpool=(i % 2 == 1))
            for i in range(self.num_blocks)
        ]
        self.trunk = nn.Sequential(*blocks)
        self.trunk_bn = nn.BatchNorm2d(self.channels)

        # Dual policy head (current move + predicted opponent reply)
        self.policy_trunk = nn.Sequential(
            nn.Conv2d(self.channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.policy_out = nn.Conv2d(48, 2, kernel_size=1, bias=True)

        # Auxiliary cell ownership head
        self.ownership_head = nn.Sequential(
            nn.Conv2d(self.channels, 24, kernel_size=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=1, bias=True),
        )

        # Value + Moves-Left head
        self.value_fc1 = nn.Linear(self.channels * 2, 192)
        self.value_out = nn.Linear(192, 1)
        self.moves_left_out = nn.Linear(192, 1)

    def forward(self, x):
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        h = F.relu(self.trunk_bn(self.trunk(h)), inplace=True)

        p2 = self.policy_out(self.policy_trunk(h))
        policy_logits = p2[:, 0].flatten(1)
        opp_policy_logits = p2[:, 1].flatten(1)
        ownership_logits = self.ownership_head(h).flatten(1)

        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        v = F.relu(self.value_fc1(torch.cat([g_mean, g_max], dim=1)), inplace=True)
        value = torch.tanh(self.value_out(v)).squeeze(1)
        moves_left = F.softplus(self.moves_left_out(v)).squeeze(1)
        return policy_logits, value, ownership_logits, opp_policy_logits, moves_left

    def forward_search(self, x):
        """Fast inference forward skipping aux ownership/opp-policy/moves-left heads."""
        h = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)
        h = F.relu(self.trunk_bn(self.trunk(h)), inplace=True)

        pt = self.policy_trunk(h)
        policy_logits = F.conv2d(pt, self.policy_out.weight[:1], self.policy_out.bias[:1]).flatten(1)

        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        v = F.relu(self.value_fc1(torch.cat([g_mean, g_max], dim=1)), inplace=True)
        value = torch.tanh(self.value_out(v)).squeeze(1)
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
            if isinstance(self.policy_trunk[1], nn.BatchNorm2d):
                _fuse_conv_bn_inplace(self.policy_trunk[0], self.policy_trunk[1])
                self.policy_trunk[1] = nn.Identity()
            if isinstance(self.ownership_head[1], nn.BatchNorm2d):
                _fuse_conv_bn_inplace(self.ownership_head[0], self.ownership_head[1])
                self.ownership_head[1] = nn.Identity()
            for blk in self.trunk:
                if getattr(blk, "use_gpool", False) and isinstance(blk.gp_bn, nn.BatchNorm2d):
                    _fuse_linear_bn_inplace(blk.gp_fc1, blk.gp_bn)
                    blk.gp_bn = nn.Identity()


def model_metadata_v7(channels=128, num_blocks=10):
    return {
        "model_name": MODEL_NAME_V7,
        "model_version": MODEL_VERSION_V7,
        "encoding_version": ENCODING_VERSION_V7,
        "in_planes": NUM_PLANES_V7,
        "channels": int(channels),
        "num_blocks": int(num_blocks),
        "policy_size": POLICY_SIZE,
    }
