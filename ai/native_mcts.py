# -*- coding: utf-8 -*-
"""hex_mcts_core.dll 的轻量 ctypes 封装（零第三方依赖，缺失时自动回退纯 Python）。"""
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time

from hex_board import BLUE, COLS, EMPTY, RED, ROWS

TOTAL = ROWS * COLS
API_VERSION = 3


class _CSearchParams(ctypes.Structure):
    _fields_ = [
        ("explore_c", ctypes.c_float),
        ("rave_equiv_bias", ctypes.c_float),
        ("rave_k", ctypes.c_float),
        ("prog_bias", ctypes.c_float),
        ("prior_visits", ctypes.c_float),
        ("expand_threshold", ctypes.c_int32),
        ("pw_base", ctypes.c_int32),
        ("pw_coeff", ctypes.c_float),
        ("use_edge3_rollout", ctypes.c_int32),
        ("use_lgr", ctypes.c_int32),
        ("lgr_prob", ctypes.c_float),
        ("use_dead_prune_tree", ctypes.c_int32),
        ("use_amaf_only_random", ctypes.c_int32),
        ("min_iterations", ctypes.c_int32),
        ("stop_on_root_proven", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("use_lgr2", ctypes.c_int32),
        ("lgr2_prob", ctypes.c_float),
        ("use_hsearch_vc", ctypes.c_int32),
        ("use_inferior_fill", ctypes.c_int32),
        ("vc_time_ms", ctypes.c_float),
        ("use_shared_tree", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class NativeSearchConfig:
    """C11 多线程 Shared-Tree MCTS-RAVE-Solver + H-Search 超参数。"""

    explore_c: float = 0.00
    rave_equiv_bias: float = 0.0025
    rave_k: float = 0.0
    prog_bias: float = 0.00
    prior_visits: float = 12.0
    expand_threshold: int = 24
    pw_base: int = 6
    pw_coeff: float = 1.8
    use_edge3_rollout: bool = True
    use_lgr: bool = True
    lgr_prob: float = 0.45
    use_dead_prune_tree: bool = True
    use_amaf_only_random: bool = False
    min_iterations: int = 16
    stop_on_root_proven: bool = True
    num_threads: int = 0
    use_lgr2: bool = False
    lgr2_prob: float = 0.45
    use_hsearch_vc: bool = True
    use_inferior_fill: bool = True
    vc_time_ms: float = 10.0
    use_shared_tree: bool = True

    def to_c(self, *, stop_on_root_proven=None, min_iterations=None):
        stop = self.stop_on_root_proven if stop_on_root_proven is None else bool(stop_on_root_proven)
        min_it = self.min_iterations if min_iterations is None else int(min_iterations)
        return _CSearchParams(
            explore_c=float(self.explore_c),
            rave_equiv_bias=float(self.rave_equiv_bias),
            rave_k=float(self.rave_k),
            prog_bias=float(self.prog_bias),
            prior_visits=float(self.prior_visits),
            expand_threshold=int(self.expand_threshold),
            pw_base=int(self.pw_base),
            pw_coeff=float(self.pw_coeff),
            use_edge3_rollout=1 if self.use_edge3_rollout else 0,
            use_lgr=1 if self.use_lgr else 0,
            lgr_prob=float(self.lgr_prob),
            use_dead_prune_tree=1 if self.use_dead_prune_tree else 0,
            use_amaf_only_random=1 if self.use_amaf_only_random else 0,
            min_iterations=max(1, min_it),
            stop_on_root_proven=1 if stop else 0,
            num_threads=int(self.num_threads),
            use_lgr2=1 if self.use_lgr2 else 0,
            lgr2_prob=float(self.lgr2_prob),
            use_hsearch_vc=1 if self.use_hsearch_vc else 0,
            use_inferior_fill=1 if self.use_inferior_fill else 0,
            vc_time_ms=float(self.vc_time_ms),
            use_shared_tree=1 if self.use_shared_tree else 0,
        )


_LIB_LOCK = threading.Lock()
_LIB_STATE = {"loaded": False, "lib": None, "error": None}


def _candidate_lib_paths():
    here = Path(__file__).resolve().parent
    if os.name == "nt":
        return (here / "hex_mcts_core.dll",)
    return (here / "libhex_mcts_core.so", here / "libhex_mcts_core.dylib")


def load_native_lib():
    """懒加载并校验 C11 MCTS 共享库；不可用时返回 None。"""
    if _LIB_STATE["loaded"]:
        return _LIB_STATE["lib"]
    with _LIB_LOCK:
        if _LIB_STATE["loaded"]:
            return _LIB_STATE["lib"]
        lib = None
        err = None
        for path in _candidate_lib_paths():
            if not path.is_file():
                continue
            try:
                loaded = ctypes.CDLL(str(path))
                loaded.hex_mcts_api_version.argtypes = []
                loaded.hex_mcts_api_version.restype = ctypes.c_int

                if loaded.hex_mcts_api_version() != API_VERSION:
                    err = f"ABI mismatch in {path.name}"
                    continue

                loaded.hex_mcts_create.argtypes = [ctypes.c_uint64]
                loaded.hex_mcts_create.restype = ctypes.c_void_p

                loaded.hex_mcts_destroy.argtypes = [ctypes.c_void_p]
                loaded.hex_mcts_destroy.restype = None

                loaded.hex_mcts_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
                loaded.hex_mcts_seed.restype = None

                loaded.hex_mcts_reset.argtypes = [ctypes.c_void_p]
                loaded.hex_mcts_reset.restype = None

                loaded.hex_mcts_search.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint8,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_double,
                    ctypes.POINTER(_CSearchParams),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                loaded.hex_mcts_search.restype = ctypes.c_int

                loaded.hex_mcts_vc_query.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint8,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                loaded.hex_mcts_vc_query.restype = ctypes.c_int
                lib = loaded
                break
            except Exception as exc:
                err = str(exc)
        _LIB_STATE["lib"] = lib
        _LIB_STATE["error"] = err
        _LIB_STATE["loaded"] = True
        return lib


def is_native_available():
    return load_native_lib() is not None


class NativeMCTSEngine:
    """单 AI 实例独占的 C11 MCTS-RAVE-Solver 句柄封装（线程安全）。"""

    def __init__(self, seed=None):
        lib = load_native_lib()
        if lib is None:
            raise RuntimeError(f"native MCTS library unavailable: {_LIB_STATE['error']}")
        self._lib = lib
        self._lock = threading.Lock()
        initial_seed = int(seed) if seed is not None else int(time.time_ns() & 0xFFFFFFFFFFFFFFFF)
        if initial_seed == 0:
            initial_seed = 20261219
        self._handle = lib.hex_mcts_create(ctypes.c_uint64(initial_seed & 0xFFFFFFFFFFFFFFFF))
        if not self._handle:
            raise MemoryError("failed to allocate HexMCTSEngine")

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.hex_mcts_destroy(self._handle)
                self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_seed(self, seed):
        with self._lock:
            if self._handle:
                val = int(seed) if seed is not None else 20261219
                self._lib.hex_mcts_seed(self._handle, ctypes.c_uint64(val & 0xFFFFFFFFFFFFFFFF))

    def reset_tree(self):
        with self._lock:
            if self._handle:
                self._lib.hex_mcts_reset(self._handle)

    def search(self, board, player, cand_moves, cand_priors, cand_probs=None,
               *, restrict_to_cands=False, time_limit_sec=0.18,
               config=None, cancel_event=None,
               stop_on_root_proven=None, min_iterations=None):
        """执行 C 核心 MCTS-RAVE-Solver 搜索并返回 ``(best_move, stats_dict, meta_dict)``。"""
        cfg = config or NativeSearchConfig()
        n_cands = len(cand_moves)
        if n_cands == 0:
            return None, {}, {"total_visits": 0, "iterations": 0, "reused_visits": 0, "proven_winner": 0}

        flat = (ctypes.c_uint8 * TOTAL)()
        for r in range(ROWS):
            row = board.grid[r]
            base = r * COLS
            for q in range(COLS):
                flat[base + q] = row[q]

        hist = board.history
        hist_len = min(len(hist), TOTAL)
        h_moves = (ctypes.c_uint8 * max(1, hist_len))()
        h_colors = (ctypes.c_uint8 * max(1, hist_len))()
        for i in range(hist_len):
            q, r, color = hist[i]
            h_moves[i] = r * COLS + q
            h_colors[i] = color

        c_moves = (ctypes.c_int32 * n_cands)()
        c_priors = (ctypes.c_float * n_cands)()
        c_probs = (ctypes.c_float * n_cands)()
        for i in range(n_cands):
            q, r = cand_moves[i]
            c_moves[i] = r * COLS + q
            c_priors[i] = float(cand_priors[i])
            c_probs[i] = float(cand_probs[i]) if cand_probs is not None else float(cand_priors[i])

        out_visits = (ctypes.c_uint32 * TOTAL)()
        out_wins = (ctypes.c_float * TOTAL)()
        out_proven = (ctypes.c_uint8 * TOTAL)()
        out_meta = (ctypes.c_int32 * 8)()

        cancel_flag = ctypes.c_int32(0)
        stop_watcher = None
        watcher_thread = None
        if cancel_event is not None:
            if cancel_event.is_set():
                cancel_flag.value = 1
            else:
                stop_watcher = threading.Event()

                def _watch():
                    while not stop_watcher.wait(0.002):
                        if cancel_event.is_set():
                            cancel_flag.value = 1
                            return

                watcher_thread = threading.Thread(target=_watch, daemon=True)
                watcher_thread.start()

        c_params = cfg.to_c(
            stop_on_root_proven=stop_on_root_proven,
            min_iterations=min_iterations,
        )

        try:
            with self._lock:
                if not self._handle:
                    raise RuntimeError("NativeMCTSEngine already closed")
                rc = self._lib.hex_mcts_search(
                    self._handle,
                    flat,
                    ctypes.c_uint8(player),
                    h_moves,
                    h_colors,
                    ctypes.c_int32(hist_len),
                    c_moves,
                    c_priors,
                    c_probs,
                    ctypes.c_int32(n_cands),
                    ctypes.c_int32(1 if restrict_to_cands else 0),
                    ctypes.c_double(max(0.002, float(time_limit_sec))),
                    ctypes.byref(c_params),
                    ctypes.byref(cancel_flag),
                    out_visits,
                    out_wins,
                    out_proven,
                    out_meta,
                )
        finally:
            if stop_watcher is not None:
                stop_watcher.set()
            if watcher_thread is not None:
                watcher_thread.join(0.05)

        if rc != 0:
            raise RuntimeError(f"hex_mcts_search failed with rc={rc}")

        opponent = BLUE if player == RED else RED
        stats = {}
        best_move = None
        best_key = None
        for idx in range(TOTAL):
            v = int(out_visits[idx])
            if v == 0 and out_proven[idx] == 0:
                continue
            q, r = idx % COLS, idx // COLS
            if board.grid[r][q] != EMPTY:
                continue
            w = float(out_wins[idx])
            pv = int(out_proven[idx])
            move = (q, r)
            stats[move] = [v, w]
            win_rate = w / v if v > 0 else 0.0
            proven_rank = 2 if pv == player else (0 if pv == opponent else 1)
            key = (proven_rank, v, win_rate, -q, -r)
            if best_key is None or key > best_key:
                best_key = key
                best_move = move

        meta = {
            "total_visits": int(out_meta[0]),
            "iterations": int(out_meta[1]),
            "reused_visits": int(out_meta[2]),
            "proven_winner": int(out_meta[3]),
            "threads_used": int(out_meta[4]),
            "vc_flags": int(out_meta[5]),
            "dead_count": int(out_meta[6]),
            "mustplay_size": int(out_meta[7]),
        }
        return best_move, stats, meta

    def vc_query(self, board, player, time_limit_ms=12.0):
        """直接调用 C11 H-Search 虚连接与劣势格分析。"""
        flat = (ctypes.c_uint8 * TOTAL)()
        for r in range(ROWS):
            row = board.grid[r]
            base = r * COLS
            for q in range(COLS):
                flat[base + q] = row[q]
        out_dead = (ctypes.c_uint8 * TOTAL)()
        out_mustplay = (ctypes.c_uint8 * TOTAL)()
        out_meta = (ctypes.c_int32 * 6)()
        with self._lock:
            if not self._handle:
                raise RuntimeError("NativeMCTSEngine already closed")
            rc = self._lib.hex_mcts_vc_query(
                self._handle,
                flat,
                ctypes.c_uint8(player),
                ctypes.c_double(max(0.5, float(time_limit_ms))),
                out_dead,
                out_mustplay,
                out_meta,
            )
        if rc != 0:
            raise RuntimeError(f"hex_mcts_vc_query failed with rc={rc}")
        dead = {(i % COLS, i // COLS) for i in range(TOTAL) if out_dead[i]}
        mustplay = {(i % COLS, i // COLS) for i in range(TOTAL) if out_mustplay[i]}
        wm = int(out_meta[2])
        win_move = (wm % COLS, wm // COLS) if 0 <= wm < TOTAL else None
        return {
            "self_vc_win": bool(out_meta[0]),
            "self_sc_win": bool(out_meta[1]),
            "self_win_move": win_move,
            "opp_vc_win": bool(out_meta[3]),
            "opp_sc_win": bool(out_meta[4]),
            "mustplay": mustplay,
            "dead_cells": dead,
        }
