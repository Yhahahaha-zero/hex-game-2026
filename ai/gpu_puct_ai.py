# -*- coding: utf-8 -*-
"""World-Class Batched GPU-Leaf DAG-PUCT + H-Search AI Engine (RTX 5060 BF16).

Pairs the C11 Zobrist DAG-PUCT + H-Search core (``hex_puct_core.dll``) with
in-process RTX 5060 BF16 batched neural evaluation (``HexNetV6`` / ``HexNetV7``).
Gracefully falls back to ``HybridAI`` (12t Shared-Tree C11) if CUDA or the
native library is unavailable.
"""
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time

import numpy as np

from hex_board import BLUE, COLS, EMPTY, RED, ROWS, cell_name
from hex_ai import winning_moves
from ai.explanation import AIExplanation
from ai.tactics import (
    block_multiple_threats,
    opponent_threats,
)

TOTAL = ROWS * COLS
PUCT_API_VERSION = 1
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V6_PT = WORKSPACE_ROOT / "models" / "hex_model_v6.pt"
DEFAULT_V7_PT = WORKSPACE_ROOT / "models" / "hex_model_v7.pt"


class _CPuctParams(ctypes.Structure):
    _fields_ = [
        ("cpuct_init", ctypes.c_float),
        ("cpuct_base", ctypes.c_float),
        ("fpu_reduction", ctypes.c_float),
        ("root_fpu_reduction", ctypes.c_float),
        ("policy_temp", ctypes.c_float),
        ("dirichlet_alpha", ctypes.c_float),
        ("dirichlet_eps", ctypes.c_float),
        ("vloss_weight", ctypes.c_float),
        ("use_dead_prune", ctypes.c_int32),
        ("use_hsearch_root", ctypes.c_int32),
        ("use_hsearch_internal", ctypes.c_int32),
        ("internal_vc_visits", ctypes.c_int32),
        ("root_vc_ms", ctypes.c_float),
        ("internal_vc_ms", ctypes.c_float),
        ("n_planes", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class PuctSearchConfig:
    cpuct_init: float = 1.35
    cpuct_base: float = 19652.0
    fpu_reduction: float = 0.22
    root_fpu_reduction: float = 0.10
    policy_temp: float = 1.0
    dirichlet_alpha: float = 0.0
    dirichlet_eps: float = 0.0
    vloss_weight: float = 1.0
    use_dead_prune: bool = True
    use_hsearch_root: bool = True
    use_hsearch_internal: bool = True
    internal_vc_visits: int = 256
    root_vc_ms: float = 20.0
    internal_vc_ms: float = 1.5
    n_planes: int = 12
    batch_size: int = 64
    max_nodes: int = 700000
    max_edges: int = 24000000

    def to_c(self, *, dirichlet_alpha=None, dirichlet_eps=None, use_hsearch_root=None):
        da = self.dirichlet_alpha if dirichlet_alpha is None else float(dirichlet_alpha)
        de = self.dirichlet_eps if dirichlet_eps is None else float(dirichlet_eps)
        hr = self.use_hsearch_root if use_hsearch_root is None else bool(use_hsearch_root)
        return _CPuctParams(
            cpuct_init=float(self.cpuct_init),
            cpuct_base=float(self.cpuct_base),
            fpu_reduction=float(self.fpu_reduction),
            root_fpu_reduction=float(self.root_fpu_reduction),
            policy_temp=float(self.policy_temp),
            dirichlet_alpha=float(da),
            dirichlet_eps=float(de),
            vloss_weight=float(self.vloss_weight),
            use_dead_prune=1 if self.use_dead_prune else 0,
            use_hsearch_root=1 if hr else 0,
            use_hsearch_internal=1 if self.use_hsearch_internal else 0,
            internal_vc_visits=int(self.internal_vc_visits),
            root_vc_ms=float(self.root_vc_ms),
            internal_vc_ms=float(self.internal_vc_ms),
            n_planes=int(self.n_planes),
        )


_PUCT_LIB_LOCK = threading.Lock()
_PUCT_LIB_STATE = {"loaded": False, "lib": None, "error": None}


def load_puct_lib():
    if _PUCT_LIB_STATE["loaded"]:
        return _PUCT_LIB_STATE["lib"]
    with _PUCT_LIB_LOCK:
        if _PUCT_LIB_STATE["loaded"]:
            return _PUCT_LIB_STATE["lib"]
        here = Path(__file__).resolve().parent
        paths = (here / "hex_puct_core.dll",) if os.name == "nt" else (
            here / "libhex_puct_core.so", here / "libhex_puct_core.dylib"
        )
        lib = None
        err = None
        for p in paths:
            if not p.is_file():
                continue
            try:
                ld = ctypes.CDLL(str(p))
                ld.hex_puct_api_version.argtypes = []
                ld.hex_puct_api_version.restype = ctypes.c_int
                if ld.hex_puct_api_version() != PUCT_API_VERSION:
                    err = f"PUCT ABI mismatch in {p.name}"
                    continue

                ld.hex_puct_create.argtypes = [ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32]
                ld.hex_puct_create.restype = ctypes.c_void_p

                ld.hex_puct_destroy.argtypes = [ctypes.c_void_p]
                ld.hex_puct_destroy.restype = None

                ld.hex_puct_reset.argtypes = [ctypes.c_void_p]
                ld.hex_puct_reset.restype = None

                ld.hex_encode_batch_c.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_encode_batch_c.restype = None

                ld.hex_puct_begin_search.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint8,
                    ctypes.c_int32,
                    ctypes.POINTER(_CPuctParams),
                ]
                ld.hex_puct_begin_search.restype = ctypes.c_int

                ld.hex_puct_collect_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_puct_collect_batch.restype = ctypes.c_int

                ld.hex_puct_apply_batch.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_puct_apply_batch.restype = ctypes.c_int

                ld.hex_puct_collect_batch_slot.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_puct_collect_batch_slot.restype = ctypes.c_int

                ld.hex_puct_apply_batch_slot.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_puct_apply_batch_slot.restype = ctypes.c_int

                ld.hex_puct_abort_pending.argtypes = [ctypes.c_void_p]
                ld.hex_puct_abort_pending.restype = None

                ld.hex_puct_get_result.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_float),
                ]
                ld.hex_puct_get_result.restype = ctypes.c_int

                lib = ld
                break
            except Exception as exc:
                err = str(exc)
        _PUCT_LIB_STATE["lib"] = lib
        _PUCT_LIB_STATE["error"] = err
        _PUCT_LIB_STATE["loaded"] = True
        return lib


def is_gpu_puct_available():
    if load_puct_lib() is None:
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}


class _CUDAGraphBucket:
    """Static-shape CUDA Graph bucket (H2D FP32 -> BF16 NHWC forward_search -> FP32 outputs)."""

    def __init__(self, model, batch_size, in_planes, device, eval_dtype, use_nhwc, stream):
        import torch

        self.batch_size = int(batch_size)
        self.static_in = torch.zeros(
            (self.batch_size, in_planes, ROWS, COLS), dtype=torch.float32, device=device
        )
        forward_fn = getattr(model, "forward_search", None) or model

        def _run_step():
            x = self.static_in.to(dtype=eval_dtype)
            if use_nhwc:
                x = x.to(memory_format=torch.channels_last)
            out = forward_fn(x)
            return out[0].float().contiguous(), out[1].float().contiguous()

        # Warm up cuDNN / allocator strictly on this non-default capture stream
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                _run_step()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), torch.inference_mode():
            self.static_pol, self.static_val = _run_step()
        stream.synchronize()
        self.graph = graph


class CUDAGraphRunner:
    """Thread-safe CUDA Graph bucket cache & FIFO async stream dispatcher."""

    def __init__(self, model, in_planes, device, eval_dtype, use_nhwc, initial_buckets=(1, 16, 32, 48, 64)):
        import torch

        self.model = model
        self.in_planes = int(in_planes)
        self.device = device
        self.eval_dtype = eval_dtype
        self.use_nhwc = bool(use_nhwc)
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.buckets = {}
        self.enabled = False

        if device.type == "cuda":
            try:
                for bsz in initial_buckets:
                    self.buckets[int(bsz)] = _CUDAGraphBucket(
                        model, bsz, self.in_planes, device, eval_dtype, use_nhwc, self.stream
                    )
                self.enabled = True
            except Exception:
                self.buckets.clear()
                self.enabled = False

    def ensure_bucket(self, bsz):
        bsz = int(bsz)
        if not self.enabled:
            return None
        b = self.buckets.get(bsz)
        if b is not None:
            return b
        with self.lock:
            b = self.buckets.get(bsz)
            if b is not None:
                return b
            try:
                b = _CUDAGraphBucket(
                    self.model, bsz, self.in_planes, self.device, self.eval_dtype, self.use_nhwc, self.stream
                )
                self.buckets[bsz] = b
                return b
            except Exception:
                return None

    def launch_async(self, host_in_tensor, count, pad_n, host_pol_tensor, host_val_tensor, done_event):
        """Enqueue H2D -> CUDA Graph replay -> D2H onto FIFO stream and record done_event."""
        import torch

        bucket = self.ensure_bucket(pad_n) if self.enabled else None
        with self.lock:
            with torch.cuda.stream(self.stream), torch.inference_mode():
                if bucket is not None:
                    bucket.static_in[:count].copy_(host_in_tensor[:count], non_blocking=True)
                    bucket.graph.replay()
                    host_pol_tensor[:count].copy_(bucket.static_pol[:count], non_blocking=True)
                    host_val_tensor[:count].copy_(bucket.static_val[:count], non_blocking=True)
                else:
                    forward_fn = getattr(self.model, "forward_search", None) or self.model
                    x = host_in_tensor[:pad_n].to(
                        device=self.device, dtype=self.eval_dtype, non_blocking=True
                    )
                    if self.use_nhwc:
                        x = x.to(memory_format=torch.channels_last)
                    out = forward_fn(x)
                    host_pol_tensor[:count].copy_(out[0][:count].float(), non_blocking=True)
                    host_val_tensor[:count].copy_(out[1][:count].float(), non_blocking=True)
                done_event.record(self.stream)


def _model_cache_key(path):
    st = path.stat()
    return (path, int(st.st_mtime_ns), int(st.st_size))


def load_gpu_evaluator(model_path=None):
    """Load HexNetV7 or HexNetV6 checkpoint onto RTX 5060 BF16 with fused BN + CUDA Graph."""
    import torch

    if model_path is None:
        path = DEFAULT_V7_PT if DEFAULT_V7_PT.is_file() else DEFAULT_V6_PT
    else:
        path = Path(model_path)
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"GPU PUCT model checkpoint not found: {path}")
    cache_key = _model_cache_key(path)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    with _MODEL_LOCK:
        cache_key = _model_cache_key(path)
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]
        # Evict any superseded cached versions of the same checkpoint path
        for stale_key in [k for k in _MODEL_CACHE if isinstance(k, tuple) and k[0] == path]:
            _MODEL_CACHE.pop(stale_key, None)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}
        model_name = str(meta.get("model_name", "HexNetV6"))
        in_planes = int(meta.get("in_planes", 12))
        channels = int(meta.get("channels", 96))
        num_blocks = int(meta.get("num_blocks", 8))

        if model_name == "HexNetV7":
            from ai.model_v7 import HexNetV7
            net = HexNetV7(channels=channels, num_blocks=num_blocks, in_planes=in_planes)
        else:
            from ai.model_v6 import HexNetV6
            net = HexNetV6(channels=channels, num_blocks=num_blocks, in_planes=in_planes)

        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        net.load_state_dict(sd)
        net.eval()
        # Eval-only fusion: 6-neighbor hex masks + post-conv/linear BatchNorms
        fuser_all = getattr(net, "fuse_eval_layers", None)
        if callable(fuser_all):
            fuser_all()
        else:
            for mod in net.modules():
                fuser = getattr(mod, "fuse_hex_mask_for_eval", None)
                if callable(fuser):
                    fuser()

        use_nhwc = device.type == "cuda"
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            net.to(
                device=device,
                dtype=torch.bfloat16 if use_bf16 else torch.float32,
                memory_format=torch.channels_last,
            )
        else:
            net.to(device)

        eval_dtype = torch.bfloat16 if (device.type == "cuda" and use_bf16) else torch.float32
        # Warm up full forward(bs=1) for root ownership heatmap + capture CUDA Graphs for search buckets
        with torch.inference_mode():
            dummy1 = torch.zeros((1, in_planes, ROWS, COLS), dtype=eval_dtype, device=device)
            if use_nhwc:
                dummy1 = dummy1.to(memory_format=torch.channels_last)
            net(dummy1)
            if device.type == "cuda":
                torch.cuda.synchronize()

        graph_runner = CUDAGraphRunner(
            net, in_planes, device, eval_dtype, use_nhwc, initial_buckets=(1, 16, 32, 48, 64)
        )

        bundle = {
            "model": net,
            "device": device,
            "use_bf16": use_bf16,
            "use_nhwc": use_nhwc,
            "eval_dtype": eval_dtype,
            "in_planes": in_planes,
            "model_name": model_name,
            "path": str(path),
            "cache_key": cache_key,
            "graph_runner": graph_runner,
        }
        _MODEL_CACHE[cache_key] = bundle
        return bundle


class GPUPuctAI:
    """KataHex + Benzene Dual-Brain AI: C11 DAG-PUCT + H-Search + RTX 5060 BF16."""

    name = "GPUPuctAI"

    def __init__(self, time_limit=2.00, seed=20261219, model_path=None,
                 config=None, adaptive_time=False, max_time_limit=8.0,
                 use_opening_book=True):
        self.time_limit = max(0.08, float(time_limit))
        self.time_limit_ms = int(self.time_limit * 1000)
        self.adaptive_time = bool(adaptive_time)
        self.max_time_limit = max(self.time_limit, float(max_time_limit))
        self.seed = seed
        self.use_opening_book = bool(use_opening_book)
        self.model_path = model_path
        self._cancel_event = None
        self._move_now_event = None
        self._progress_callback = None
        self.last_explanation = None
        self.last_ownership = None
        self.last_ponder_iterations = 0
        self.analysis_candidate_limit = 8
        self._lock = threading.Lock()
        self._handle = None
        self._lib = None
        self._bundle = None
        self._fallback_ai = None

        lib = load_puct_lib()
        if lib is not None:
            try:
                self._bundle = load_gpu_evaluator(model_path)
                in_planes = self._bundle["in_planes"]
                base_cfg = config or PuctSearchConfig(n_planes=in_planes)
                if base_cfg.n_planes != in_planes:
                    base_cfg = PuctSearchConfig(**{**base_cfg.__dict__, "n_planes": in_planes})
                self.config = base_cfg
                self._lib = lib
                self._handle = lib.hex_puct_create(
                    ctypes.c_uint64(int(seed or 20261219) & 0xFFFFFFFFFFFFFFFF),
                    ctypes.c_int32(self.config.max_nodes),
                    ctypes.c_int32(self.config.max_edges),
                )
                # Dual-slot pinned host buffers + CUDA events for double-buffered async CPU/GPU pipeline
                bs = self.config.batch_size
                import torch as _torch
                is_cuda = self._bundle["device"].type == "cuda"
                self._planes_tensors = []
                self._planes_bufs = []
                self._logits_tensors = []
                self._logits_bufs = []
                self._values_tensors = []
                self._values_bufs = []
                self._done_events = []
                for _ in range(2):
                    pt = _torch.zeros((bs, in_planes, ROWS, COLS), dtype=_torch.float32, pin_memory=is_cuda)
                    lt = _torch.zeros((bs, TOTAL), dtype=_torch.float32, pin_memory=is_cuda)
                    vt = _torch.zeros((bs,), dtype=_torch.float32, pin_memory=is_cuda)
                    self._planes_tensors.append(pt)
                    self._planes_bufs.append(pt.numpy())
                    self._logits_tensors.append(lt)
                    self._logits_bufs.append(lt.numpy())
                    self._values_tensors.append(vt)
                    self._values_bufs.append(vt.numpy())
                    self._done_events.append(_torch.cuda.Event() if is_cuda else None)
                # Compatibility aliases pointing to slot 0
                self._planes_tensor = self._planes_tensors[0]
                self._planes_buf = self._planes_bufs[0]
                self._logits_buf = self._logits_bufs[0]
                self._values_buf = self._values_bufs[0]
                self.name = f"GPU-PUCT·{self._bundle['model_name']}"
            except Exception:
                self._handle = None

        if self._handle is None:
            from ai.hybrid_ai import HybridAI
            self.config = config or PuctSearchConfig()
            self._fallback_ai = HybridAI(time_limit=self.time_limit, seed=seed)
            self.name = self._fallback_ai.name

    @property
    def using_gpu_puct(self):
        return self._handle is not None and self._bundle is not None and self._bundle["device"].type == "cuda"

    @property
    def _active_prior_backend(self):
        if self.using_gpu_puct:
            return f"rtx5060-{self._bundle['model_name'].lower()}"
        if self._fallback_ai is not None:
            return getattr(self._fallback_ai, "_active_prior_backend", None)
        return None

    def close(self):
        with self._lock:
            if self._handle and self._lib:
                self._lib.hex_puct_destroy(self._handle)
                self._handle = None
        if self._fallback_ai is not None:
            self._fallback_ai.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_cancel_event(self, cancel_event):
        self._cancel_event = cancel_event
        if self._fallback_ai is not None:
            self._fallback_ai.set_cancel_event(cancel_event)

    def set_move_now_event(self, move_now_event):
        self._move_now_event = move_now_event
        if self._fallback_ai is not None and hasattr(self._fallback_ai, "set_move_now_event"):
            self._fallback_ai.set_move_now_event(move_now_event)

    def set_progress_callback(self, callback):
        self._progress_callback = callback
        if self._fallback_ai is not None and hasattr(self._fallback_ai, "set_progress_callback"):
            self._fallback_ai.set_progress_callback(callback)

    def reset_tree(self):
        with self._lock:
            if self._handle and self._lib:
                self._lib.hex_puct_reset(self._handle)
        if self._fallback_ai is not None:
            self._fallback_ai.reset_tree()

    def _pick_pad_bucket(self, count):
        bs_cap = self.config.batch_size
        if count <= 1:
            return 1
        if count <= 16 and bs_cap >= 16:
            return 16
        if count <= 32 and bs_cap >= 32:
            return 32
        if count <= 48 and bs_cap >= 48:
            return 48
        return bs_cap

    def _launch_slot_gpu(self, slot, count):
        b = self._bundle
        pad_n = self._pick_pad_bucket(count)
        runner = b.get("graph_runner")
        if b["device"].type == "cuda" and runner is not None:
            runner.launch_async(
                self._planes_tensors[slot],
                count,
                pad_n,
                self._logits_tensors[slot],
                self._values_tensors[slot],
                self._done_events[slot],
            )
            return
        # Pure CPU fallback path
        import torch
        forward_fn = getattr(b["model"], "forward_search", None) or b["model"]
        with torch.inference_mode():
            out = forward_fn(self._planes_tensors[slot][:pad_n])
            self._logits_bufs[slot][:count] = out[0][:count].float().numpy()
            self._values_bufs[slot][:count] = out[1][:count].float().numpy()

    def _wait_slot_gpu(self, slot):
        ev = self._done_events[slot]
        if ev is not None:
            ev.synchronize()

    def _eval_batch_gpu(self, count, slot=0):
        self._launch_slot_gpu(slot, count)
        self._wait_slot_gpu(slot)

    def _eval_root_snapshot(self, board, player):
        """Stream-safe single root forward pass returning (ownership_2d, root_win_rate_01)."""
        if self._bundle is None:
            return None, None
        import torch

        b = self._bundle
        flat = np.asarray(board.grid, dtype=np.uint8).reshape(1, TOTAL)
        pl = np.asarray([player], dtype=np.uint8)
        last_idx = -1
        if board.history:
            lq, lr, _ = board.history[-1]
            last_idx = lr * COLS + lq
        li = np.asarray([last_idx], dtype=np.int32)
        buf = np.zeros((1, b["in_planes"], ROWS, COLS), dtype=np.float32)
        self._lib.hex_encode_batch_c(
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            li.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            1, b["in_planes"],
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        runner = b.get("graph_runner")
        if b["device"].type == "cuda" and runner is not None and runner.stream is not None:
            with runner.lock:
                with torch.cuda.stream(runner.stream), torch.inference_mode():
                    x = torch.from_numpy(buf).to(
                        device=b["device"], dtype=b["eval_dtype"], non_blocking=True
                    )
                    if b["use_nhwc"]:
                        x = x.to(memory_format=torch.channels_last)
                    out = b["model"](x)
                    own_t = torch.sigmoid(out[2][0].float()).cpu()
                    val_t = out[1][0].float().cpu()
                runner.stream.synchronize()
            own_canon = own_t.numpy().reshape(ROWS, COLS)
            val_raw = float(val_t.item())
        else:
            x = torch.from_numpy(buf).to(device=b["device"], dtype=b["eval_dtype"])
            if b["use_nhwc"]:
                x = x.to(memory_format=torch.channels_last)
            with torch.inference_mode():
                out = b["model"](x)
                own_canon = torch.sigmoid(out[2][0].float()).cpu().numpy().reshape(ROWS, COLS)
                val_raw = float(out[1][0].float().item())

        win_rate = round(max(0.0, min(1.0, 0.5 * (1.0 + val_raw))), 4)
        if player == RED:
            return own_canon, win_rate  # probability of RED ownership [r, q]
        # BLUE canonical: plane value is BLUE probability at [q, r] -> RED prob at [r, q] is 1 - own_canon.T
        return 1.0 - own_canon.T, win_rate

    def _eval_root_ownership(self, board, player):
        """Optional single root forward pass for UI ownership heatmap."""
        own, _ = self._eval_root_snapshot(board, player)
        return own

    def _run_puct_loop(self, board, player, budget_sec, *, cancel_event=None,
                       move_now_event=None, stop_on_proven=True, max_evals=0,
                       dirichlet_alpha=None, dirichlet_eps=None,
                       allow_adaptive=False, is_ponder=False):
        flat = np.asarray(board.grid, dtype=np.uint8).reshape(TOTAL)
        last_idx = -1
        if board.history:
            lq, lr, _ = board.history[-1]
            last_idx = lr * COLS + lq

        c_params = self.config.to_c(
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_eps=dirichlet_eps,
            use_hsearch_root=stop_on_proven and self.config.use_hsearch_root,
        )

        started = time.perf_counter()
        deadline = started + max(0.01, float(budget_sec))
        hard_deadline = started + self.max_time_limit if allow_adaptive else deadline
        bs = self.config.batch_size

        out_visits = (ctypes.c_uint32 * TOTAL)()
        out_wins = (ctypes.c_float * TOTAL)()
        out_proven = (ctypes.c_uint8 * TOTAL)()
        out_pv = (ctypes.c_int32 * 16)()
        out_meta = (ctypes.c_int32 * 10)()
        out_root_q = ctypes.c_float(0.5)

        with self._lock:
            rc = self._lib.hex_puct_begin_search(
                self._handle,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint8(player),
                ctypes.c_int32(last_idx),
                ctypes.byref(c_params),
            )
            if rc < 0:
                raise RuntimeError("hex_puct_begin_search failed")
            if rc == 0:
                evals_done = 0
                batches = 0
                next_progress_at = started + 0.16
                use_pipeline = self._bundle["device"].type == "cuda"

                def _should_stop_now(now_t):
                    nonlocal deadline
                    if cancel_event is not None and cancel_event.is_set():
                        return True
                    if move_now_event is not None and move_now_event.is_set() and evals_done > 0:
                        return True
                    if max_evals > 0 and evals_done >= max_evals:
                        return True
                    if now_t >= deadline:
                        if allow_adaptive and now_t < hard_deadline and batches >= 8:
                            self._lib.hex_puct_get_result(
                                self._handle, out_visits, out_wins, out_proven,
                                out_pv, out_meta, ctypes.byref(out_root_q),
                            )
                            if stop_on_proven and int(out_meta[3]) == player:
                                return True
                            v_arr = [int(out_visits[i]) for i in range(TOTAL) if out_visits[i] > 0]
                            v_arr.sort(reverse=True)
                            if len(v_arr) >= 2 and v_arr[0] > 0 and (v_arr[1] / v_arr[0]) > 0.65:
                                deadline = min(hard_deadline, now_t + 0.50)
                                return False
                        return True
                    return False

                def _after_apply(now_t):
                    nonlocal next_progress_at
                    if is_ponder:
                        self.last_ponder_iterations = evals_done
                    elif self._progress_callback is not None and now_t >= next_progress_at:
                        next_progress_at = now_t + 0.18
                        self._lib.hex_puct_get_result(
                            self._handle, out_visits, out_wins, out_proven,
                            out_pv, out_meta, ctypes.byref(out_root_q),
                        )
                        cands = []
                        for idx in range(TOTAL):
                            v = int(out_visits[idx])
                            if v > 0:
                                q_c, r_c = idx % COLS, idx // COLS
                                cands.append((v, float(out_wins[idx]) / v, (q_c, r_c)))
                        cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
                        tot_v = int(out_meta[0])
                        elapsed_s = max(1e-3, now_t - started)
                        est_tot = max(tot_v, int(evals_done / elapsed_s * max(0.05, deadline - started)))
                        try:
                            self._progress_callback({
                                "phase": "searching",
                                "completed": tot_v,
                                "total": est_tot,
                                "elapsed_ms": round(elapsed_s * 1000.0, 1),
                                "best_move": cands[0][2] if cands else None,
                                "candidates": tuple(
                                    {"move": mv, "visits": v, "value": round(wr, 4), "score": round(wr, 4)}
                                    for v, wr, mv in cands[:4]
                                ),
                            })
                        except Exception:
                            pass

                    if stop_on_proven and (batches & 15) == 0 and allow_adaptive and evals_done >= 12000:
                        self._lib.hex_puct_get_result(
                            self._handle, out_visits, out_wins, out_proven,
                            out_pv, out_meta, ctypes.byref(out_root_q),
                        )
                        if int(out_meta[3]) == player:
                            return True
                        v_arr = [int(out_visits[i]) for i in range(TOTAL) if out_visits[i] > 0]
                        v_arr.sort(reverse=True)
                        tot_v = sum(v_arr)
                        if tot_v >= 20000 and v_arr and (v_arr[0] / tot_v) >= 0.92:
                            return True
                    return False

                try:
                    if not use_pipeline:
                        while not _should_stop_now(time.perf_counter()):
                            got = self._lib.hex_puct_collect_batch_slot(
                                self._handle, 0, ctypes.c_int32(bs),
                                self._planes_bufs[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                            if got <= 0:
                                break
                            self._eval_batch_gpu(got, slot=0)
                            self._lib.hex_puct_apply_batch_slot(
                                self._handle, 0, ctypes.c_int32(got),
                                self._logits_bufs[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                self._values_bufs[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                            evals_done += got
                            batches += 1
                            if _after_apply(time.perf_counter()):
                                break
                    else:
                        # Double-buffered async CPU/GPU pipeline:
                        # GPU executes CUDA Graph on slot `cur` while CPU collects & 16-plane encodes `1 - cur`!
                        cur_slot = 0
                        cur_got = 0
                        stop_req = _should_stop_now(time.perf_counter())
                        if not stop_req:
                            cur_got = self._lib.hex_puct_collect_batch_slot(
                                self._handle, cur_slot, ctypes.c_int32(bs),
                                self._planes_bufs[cur_slot].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                            if cur_got > 0:
                                self._launch_slot_gpu(cur_slot, cur_got)

                        while cur_got > 0:
                            nxt_slot = 1 - cur_slot
                            nxt_got = 0
                            now = time.perf_counter()
                            # Prefetch next slot on CPU ONLY if we expect to continue and root is already expanded
                            if (not stop_req and not _should_stop_now(now)
                                    and (max_evals <= 0 or (evals_done + cur_got) < max_evals)):
                                want_nxt = bs if max_evals <= 0 else min(bs, max_evals - evals_done - cur_got)
                                nxt_got = self._lib.hex_puct_collect_batch_slot(
                                    self._handle, nxt_slot, ctypes.c_int32(want_nxt),
                                    self._planes_bufs[nxt_slot].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                )

                            # Wait for cur_slot GPU DMA completion, then launch nxt_slot IMMEDIATELY (zero GPU gap!)
                            self._wait_slot_gpu(cur_slot)
                            if nxt_got > 0:
                                self._launch_slot_gpu(nxt_slot, nxt_got)

                            # Apply cur_slot on CPU while GPU runs nxt_slot!
                            self._lib.hex_puct_apply_batch_slot(
                                self._handle, cur_slot, ctypes.c_int32(cur_got),
                                self._logits_bufs[cur_slot].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                self._values_bufs[cur_slot].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                            evals_done += cur_got
                            batches += 1
                            if _after_apply(time.perf_counter()):
                                stop_req = True

                            if nxt_got > 0:
                                cur_slot = nxt_slot
                                cur_got = nxt_got
                            else:
                                if stop_req or _should_stop_now(time.perf_counter()):
                                    break
                                # Re-seed pipeline (e.g. right after batch 0 expanded root!)
                                cur_slot = 0
                                cur_got = self._lib.hex_puct_collect_batch_slot(
                                    self._handle, 0, ctypes.c_int32(bs),
                                    self._planes_bufs[0].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                )
                                if cur_got > 0:
                                    self._launch_slot_gpu(0, cur_got)
                finally:
                    self._lib.hex_puct_abort_pending(self._handle)

            self._lib.hex_puct_get_result(
                self._handle, out_visits, out_wins, out_proven,
                out_pv, out_meta, ctypes.byref(out_root_q),
            )

        opponent = BLUE if player == RED else RED
        stats = {}
        best_move = None
        best_key = None
        for idx in range(TOTAL):
            v = int(out_visits[idx])
            pv_flag = int(out_proven[idx])
            if v == 0 and pv_flag == 0:
                continue
            q, r = idx % COLS, idx // COLS
            if board.grid[r][q] != EMPTY:
                continue
            w = float(out_wins[idx])
            mv = (q, r)
            stats[mv] = [v, w]
            wr = w / v if v > 0 else 0.0
            prank = 2 if pv_flag == player else (0 if pv_flag == opponent else 1)
            key = (prank, v, wr, -q, -r)
            if best_key is None or key > best_key:
                best_key = key
                best_move = mv

        pv_moves = []
        for i in range(16):
            idx = int(out_pv[i])
            if idx < 0 or idx >= TOTAL:
                break
            pv_moves.append((idx % COLS, idx // COLS))

        meta = {
            "total_visits": int(out_meta[0]),
            "iterations": int(out_meta[1]),
            "reused_visits": int(out_meta[2]),
            "proven_winner": int(out_meta[3]),
            "vc_flags": int(out_meta[4]),
            "dead_count": int(out_meta[5]),
            "mustplay_size": int(out_meta[6]),
            "tt_hits": int(out_meta[7]),
            "terminal_hits": int(out_meta[8]),
            "instant_win_move": int(out_meta[9]),
            "root_win_rate": round(float(out_root_q.value), 4),
            "pv": tuple(pv_moves),
            "pv_text": " → ".join(cell_name(q, r) for q, r in pv_moves[:6]),
        }
        return best_move, stats, meta

    def ponder(self, board, player_to_move, cancel_event, max_seconds=60.0):
        if self._fallback_ai is not None:
            return self._fallback_ai.ponder(board, player_to_move, cancel_event, max_seconds=max_seconds)
        if player_to_move not in (RED, BLUE) or not board.history:
            return 0
        if board.has_won(RED) or board.has_won(BLUE):
            return 0
        self.last_ponder_iterations = 0
        _, _, meta = self._run_puct_loop(
            board, player_to_move, max_seconds,
            cancel_event=cancel_event,
            stop_on_proven=False,
            allow_adaptive=False,
            is_ponder=True,
        )
        self.last_ponder_iterations = int(meta.get("iterations", 0))
        return self.last_ponder_iterations

    def _publish(self, move, tactic, started, stats=None, metadata=None):
        rows = []
        if stats:
            ordered = sorted(stats.items(), key=lambda it: (it[1][0], it[1][1], it[0]), reverse=True)
            moves = [it[0] for it in ordered]
            if move in moves:
                moves.remove(move)
                moves.insert(0, move)
            for cell in moves[:8]:
                v, w = stats[cell]
                wr = round(w / v, 4) if v else 0.0
                rows.append({
                    "move": cell,
                    "visits": v,
                    "score": wr,
                    "value": wr,
                    "reason": tactic,
                })
            score_type = "GPU-PUCT胜率"
        else:
            rows.append({"move": move, "score": None, "reason": tactic})
            score_type = "无评分"
        self.last_explanation = AIExplanation(
            selected_move=move,
            tactic=tactic,
            candidates=tuple(rows),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            search_type="gpu-dag-puct-hsearch",
            score_type=score_type,
            metadata=dict(metadata or {}),
        )

    def analysis_candidates(self, limit=None):
        if self._fallback_ai is not None:
            return self._fallback_ai.analysis_candidates(limit=limit)
        exp = self.last_explanation
        if exp is None:
            return ()
        req = max(1, min(8, self.analysis_candidate_limit if limit is None else int(limit)))
        return tuple(
            {
                "move": tuple(item["move"]),
                "base_rank": rank,
                "base_score": item.get("score"),
                "base_score_type": exp.score_type,
                "reason": item.get("reason", exp.tactic),
                "visits": item.get("visits"),
            }
            for rank, item in enumerate(exp.candidates[:req], 1)
            if item.get("move") is not None
        )

    def choose_move(self, board, player, *, max_evals=0):
        if self._fallback_ai is not None:
            mv, rsn = self._fallback_ai.choose_move(board, player)
            self.last_explanation = self._fallback_ai.last_explanation
            return mv, rsn

        started = time.perf_counter()
        legal = board.legal_moves()
        if not legal:
            raise ValueError("没有合法落子")

        def _refresh_snapshot():
            try:
                own, wr = self._eval_root_snapshot(board, player)
                self.last_ownership = own
                return wr
            except Exception:
                return None

        if not board.history and board.is_empty(5, 5):
            move = (5, 5)
            self.reset_tree()
            wr = _refresh_snapshot()
            self._publish(
                move, "中心开局", started,
                metadata={
                    "engine": "gpu-puct",
                    "prior_backend": f"rtx5060-{self._bundle['model_name'].lower()}",
                    "root_win_rate": 0.58 if wr is None else wr,
                },
            )
            return move, "中心开局"

        if self.use_opening_book and len(board.history) <= 4:
            try:
                from ai.opening_book import lookup_opening_move
                bm = lookup_opening_move(board, player)
                if bm is not None and board.is_empty(*bm):
                    wr = _refresh_snapshot()
                    meta_book = {
                        "engine": "gpu-puct-book",
                        "prior_backend": f"rtx5060-{self._bundle['model_name'].lower()}",
                    }
                    if wr is not None:
                        meta_book["root_win_rate"] = wr
                    self._publish(bm, "开局库精选", started, metadata=meta_book)
                    return bm, "开局库精选"
            except Exception:
                pass

        wins = winning_moves(board, player)
        if wins:
            move = sorted(wins)[0]
            _refresh_snapshot()
            self._publish(move, "直接获胜", started, metadata={"engine": "gpu-puct", "proven_win": True, "root_win_rate": 1.0})
            return move, "直接获胜"

        threats = opponent_threats(board, player)
        if len(threats) == 1:
            move = threats[0]
            wr = _refresh_snapshot()
            meta_t = {"engine": "gpu-puct"}
            if wr is not None:
                meta_t["root_win_rate"] = wr
            self._publish(move, "紧急防守", started, metadata=meta_t)
            return move, "紧急防守"
        if len(threats) >= 2:
            move = block_multiple_threats(board, player)
            if move is not None:
                wr = _refresh_snapshot()
                meta_t = {"engine": "gpu-puct"}
                if wr is not None:
                    meta_t["root_win_rate"] = wr
                self._publish(move, "多威胁最佳防守", started, metadata=meta_t)
                return move, "多威胁最佳防守"

        move, stats, meta = self._run_puct_loop(
            board, player, self.time_limit,
            cancel_event=self._cancel_event,
            move_now_event=self._move_now_event,
            stop_on_proven=True,
            max_evals=max_evals,
            allow_adaptive=self.adaptive_time,
        )
        if move is None:
            move = sorted(legal)[0]

        elapsed = max(1e-4, time.perf_counter() - started)
        nps = int(meta["iterations"] / elapsed)
        vc_flags = meta["vc_flags"]
        proven = meta["proven_winner"] == player
        if vc_flags & 1:
            reason = "H-Search 虚连接必胜"
        elif proven:
            reason = f"GPU-PUCT 算杀必胜 {meta['total_visits']}次"
        else:
            reason = f"GPU-PUCT {meta['total_visits']}次 ({meta['root_win_rate']*100:.0f}%)"
        if vc_flags & 2:
            reason += f" · Mustplay({meta['mustplay_size']})"

        # Compute optional ownership heatmap snapshot in <0.5ms for UI display
        try:
            self.last_ownership = self._eval_root_ownership(board, player)
        except Exception:
            self.last_ownership = None

        meta.update({
            "engine": "gpu-puct",
            "prior_backend": f"rtx5060-{self._bundle['model_name'].lower()}",
            "nps": nps,
            "proven_win": proven,
        })
        self._publish(move, reason, started, stats=stats, metadata=meta)
        return move, reason
