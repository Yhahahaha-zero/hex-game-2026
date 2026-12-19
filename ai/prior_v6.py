# -*- coding: utf-8 -*-
"""ONNX Runtime root policy/value inference helper for HexNetV6 (12x11x11-v1).

Works in any Python environment with ``onnxruntime`` installed (including no-PyTorch
environments), and maps canonical BLUE-frame policy logits back to ``(q, r)``.
"""
from pathlib import Path
import threading
import numpy as np

from hex_board import COLS, EMPTY, ROWS
from ai.encode_v6 import canonical_idx_to_move, encode_board_v6

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V6_ONNX = WORKSPACE_ROOT / "models" / "hex_model_v6.onnx"

_LOCK = threading.Lock()
_SESSIONS = {}


def get_v6_onnx_session(onnx_path=None):
    path = Path(onnx_path).resolve() if onnx_path is not None else DEFAULT_V6_ONNX.resolve()
    if path in _SESSIONS:
        return _SESSIONS[path]
    with _LOCK:
        if path in _SESSIONS:
            return _SESSIONS[path]
        sess = None
        if path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                # Prevent OpenMP thread explosion alongside multi-threaded C11 MCTS
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                providers = ort.get_available_providers()
                pick = []
                for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
                    if p in providers:
                        pick.append(p)
                sess = ort.InferenceSession(str(path), sess_options=opts, providers=pick or None)
                # Warmup once to avoid cold-start latency spike on move 1
                dummy = np.zeros((1, 12, ROWS, COLS), dtype=np.float32)
                sess.run(None, {"board": dummy})
            except Exception:
                sess = None
        _SESSIONS[path] = sess
        return sess


def predict_v6_root_policy_and_ownership(board, player, onnx_path=None):
    """Return ``(probs_dict[(q, r), float], value_float, red_ownership_grid)``."""
    sess = get_v6_onnx_session(onnx_path)
    if sess is None:
        return {}, None, None
    try:
        from hex_board import RED
        x = encode_board_v6(board, player)[None, ...]
        outputs = sess.run(None, {"board": x})
        logits = outputs[0][0].astype(np.float64)
        value = float(outputs[1][0])
        ownership = None
        if len(outputs) >= 3:
            own_logits = np.clip(outputs[2][0].astype(np.float64), -20.0, 20.0)
            own_canon = (1.0 / (1.0 + np.exp(-own_logits))).reshape(ROWS, COLS).astype(np.float32)
            ownership = own_canon if player == RED else (1.0 - own_canon.T)

        legal_indices = []
        legal_moves = []
        for idx in range(ROWS * COLS):
            q, r = canonical_idx_to_move(idx, player)
            if board.grid[r][q] == EMPTY:
                legal_indices.append(idx)
                legal_moves.append((q, r))
        if not legal_indices:
            return {}, value, ownership

        sub = logits[legal_indices]
        sub = sub - np.max(sub)
        ex = np.exp(sub)
        probs = ex / np.sum(ex)
        return {mv: float(p) for mv, p in zip(legal_moves, probs)}, value, ownership
    except Exception:
        return {}, None, None


def predict_v6_root_policy(board, player, onnx_path=None):
    """Return ``(probs_dict[(q, r), float], value_float)`` or ``({}, None)``."""
    probs, value, _ = predict_v6_root_policy_and_ownership(board, player, onnx_path=onnx_path)
    return probs, value


def predict_v6_children_values(board, player, moves, onnx_path=None):
    """Batched 1-ply HexNetV6 value evaluation for candidate root moves.

    Returns ``dict[(q, r), float]`` mapping each move to win probability in ``[0, 1]``
    from ``player``'s perspective (``0.5 * (1.0 - opp_value)``).
    """
    sess = get_v6_onnx_session(onnx_path)
    if sess is None or not moves:
        return {}
    from hex_board import BLUE, RED
    from ai.encode_v6 import canonicalize_grid, encode_canonical_grid

    opp = BLUE if player == RED else RED
    opp_is_first = (opp == RED)
    batch = []
    valid_moves = []
    base_grid = np.asarray(board.grid, dtype=np.int8)
    try:
        for q, r in moves:
            if base_grid[r, q] != EMPTY:
                continue
            g = base_grid.copy()
            g[r, q] = player
            canon = canonicalize_grid(g, opp)
            batch.append(encode_canonical_grid(canon, is_first_player=opp_is_first))
            valid_moves.append((q, r))
        if not batch:
            return {}
        x = np.asarray(batch, dtype=np.float32)
        outputs = sess.run(None, {"board": x})
        opp_vals = outputs[1]
        out = {}
        for mv, ov in zip(valid_moves, opp_vals):
            # opp_value in [-1, +1] -> player's win probability in [0, 1]
            p_win = 0.5 * (1.0 - float(ov))
            out[mv] = max(0.02, min(0.98, p_win))
        return out
    except Exception:
        return {}
