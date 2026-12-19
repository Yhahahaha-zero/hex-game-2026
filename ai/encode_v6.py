# -*- coding: utf-8 -*-
"""Canonical 12-plane Hex-aware board encoder for HexNetV6 (12x11x11-v1).

Physically separate from ``encode.py`` (``3x11x11-v1``) so HexNetV5 contracts
and tests remain completely untouched.

Canonical frame:
- When ``player == RED``: board stays in native ``[r][q]`` orientation
  (self connects top ``r=0`` to bottom ``r=10``).
- When ``player == BLUE``: board is transposed ``(q, r) -> (r, q)`` with
  colors swapped so self STILL connects top ``r=0`` to bottom ``r=10``.
  Policy indices must be transposed back via ``canonical_idx_to_move()``.
"""
from collections import deque
import numpy as np

from hex_board import BLUE, COLS, EMPTY, RED, ROWS

ENCODING_VERSION_V6 = "12x11x11-v1"
NUM_PLANES_V6 = 12

# 6 exact hex neighbor offsets in (dq, dr) matching board[r][q]
_DIRS = ((1, 0), (-1, 0), (1, -1), (0, -1), (0, 1), (-1, 1))
_RING_DQ = (0, 1, 1, 0, -1, -1)
_RING_DR = (-1, -1, 0, 1, 1, 0)
_BRIDGE_SPECS = (
    (1, -2, 0, -1, 1, -1),
    (2, -1, 1, -1, 1, 0),
    (1, 1, 1, 0, 0, 1),
    (-1, 2, 0, 1, -1, 1),
    (-2, 1, -1, 1, -1, 0),
    (-1, -1, -1, 0, 0, -1),
)

_ROW_GRADIENT = np.linspace(0.0, 1.0, ROWS, dtype=np.float32)[:, None].repeat(COLS, axis=1)


def _edge_reach(grid_bool, start_cells):
    visited = np.zeros((ROWS, COLS), dtype=np.float32)
    q = deque()
    for r, c in start_cells:
        if grid_bool[r, c] and visited[r, c] == 0.0:
            visited[r, c] = 1.0
            q.append((r, c))
    while q:
        r, c = q.popleft()
        for dc, dr in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS and grid_bool[nr, nc] and visited[nr, nc] == 0.0:
                visited[nr, nc] = 1.0
                q.append((nr, nc))
    return visited


def _bridge_carrier_mask(canon, color, vertical=True):
    mask = np.zeros((ROWS, COLS), dtype=np.float32)
    for r in range(ROWS):
        for c in range(COLS):
            if canon[r, c] != color:
                continue
            for dq, dr, c1q, c1r, c2q, c2r in _BRIDGE_SPECS:
                tr, tc = r + dr, c + dq
                if 0 <= tr < ROWS and 0 <= tc < COLS and canon[tr, tc] == color:
                    p1r, p1c = r + c1r, c + c1q
                    p2r, p2c = r + c2r, c + c2q
                    if canon[p1r, p1c] == EMPTY and canon[p2r, p2c] == EMPTY:
                        mask[p1r, p1c] = 1.0
                        mask[p2r, p2c] = 1.0
            if vertical:
                if r == 1 and c < COLS - 1 and canon[0, c] == EMPTY and canon[0, c + 1] == EMPTY:
                    mask[0, c] = 1.0
                    mask[0, c + 1] = 1.0
                elif r == ROWS - 2 and c > 0 and canon[ROWS - 1, c] == EMPTY and canon[ROWS - 1, c - 1] == EMPTY:
                    mask[ROWS - 1, c] = 1.0
                    mask[ROWS - 1, c - 1] = 1.0
            else:
                if c == 1 and r < ROWS - 1 and canon[r, 0] == EMPTY and canon[r + 1, 0] == EMPTY:
                    mask[r, 0] = 1.0
                    mask[r + 1, 0] = 1.0
                elif c == COLS - 2 and r > 0 and canon[r, COLS - 1] == EMPTY and canon[r - 1, COLS - 1] == EMPTY:
                    mask[r, COLS - 1] = 1.0
                    mask[r - 1, COLS - 1] = 1.0
    return mask


def _dead_cell_mask(canon):
    dead = np.zeros((ROWS, COLS), dtype=np.float32)
    for r in range(ROWS):
        for c in range(COLS):
            if canon[r, c] != EMPTY:
                continue
            if (r == 0 or r == ROWS - 1) and (c == 0 or c == COLS - 1):
                continue
            ring = [0] * 6
            for d in range(6):
                nr, nc = r + _RING_DR[d], c + _RING_DQ[d]
                if 0 <= nr < ROWS and 0 <= nc < COLS:
                    ring[d] = int(canon[nr, nc])
                elif nr < 0 or nr >= ROWS:
                    ring[d] = 1  # self edge (top/bottom)
                else:
                    ring[d] = 2  # opp edge (left/right)
            for i in range(6):
                a = ring[i]
                if a == 0:
                    continue
                b = ring[(i + 1) % 6]
                if a != b:
                    continue
                c2 = ring[(i + 2) % 6]
                d2 = ring[(i + 3) % 6]
                e2 = ring[(i + 4) % 6]
                if (a == c2 and a == d2) or (a == c2 and e2 != 0 and e2 != a) or (d2 != 0 and d2 == e2 and d2 != a):
                    dead[r, c] = 1.0
                    break
    return dead


def canonicalize_grid(grid, player):
    """Return canonical ``int8[11, 11]`` (1=self top-bottom, 2=opp left-right, 0=empty)."""
    arr = np.asarray(grid, dtype=np.int8)
    if player == RED:
        return arr.copy()
    if player == BLUE:
        t = arr.T.copy()
        out = np.zeros_like(t)
        out[t == BLUE] = 1
        out[t == RED] = 2
        return out
    raise ValueError(f"illegal player: {player!r}")


def move_to_canonical_idx(q, r, player):
    if player == RED:
        return r * COLS + q
    if player == BLUE:
        return q * COLS + r
    raise ValueError(f"illegal player: {player!r}")


def canonical_idx_to_move(idx, player):
    cr, cc = divmod(int(idx), COLS)
    if player == RED:
        return (cc, cr)
    if player == BLUE:
        return (cr, cc)
    raise ValueError(f"illegal player: {player!r}")


def encode_canonical_grid(canon, is_first_player=True):
    """Encode canonical ``[11, 11]`` grid into ``float32[12, 11, 11]`` tensor."""
    planes = np.zeros((NUM_PLANES_V6, ROWS, COLS), dtype=np.float32)
    self_m = canon == 1
    opp_m = canon == 2
    planes[0] = self_m
    planes[1] = opp_m
    planes[2] = canon == 0

    planes[3] = _edge_reach(self_m, [(0, c) for c in range(COLS)])
    planes[4] = _edge_reach(self_m, [(ROWS - 1, c) for c in range(COLS)])
    planes[5] = _edge_reach(opp_m, [(r, 0) for r in range(ROWS)])
    planes[6] = _edge_reach(opp_m, [(r, COLS - 1) for r in range(ROWS)])

    planes[7] = _bridge_carrier_mask(canon, 1, vertical=True)
    planes[8] = _bridge_carrier_mask(canon, 2, vertical=False)
    planes[9] = _dead_cell_mask(canon)
    if is_first_player:
        planes[10] = 1.0
    planes[11] = _ROW_GRADIENT
    return planes


def encode_board_v6(board, player):
    """Encode ``HexBoard`` from ``player`` perspective into canonical ``float32[12, 11, 11]``."""
    canon = canonicalize_grid(board.grid, player)
    return encode_canonical_grid(canon, is_first_player=(player == RED))


def flip_180_canonical(canon, policy_121, ownership_121=None):
    """Exact 180-degree Hex symmetry preserving top-bottom/left-right connectivity."""
    c_flip = canon[::-1, ::-1].copy()
    p_flip = np.asarray(policy_121, dtype=np.float32).reshape(ROWS, COLS)[::-1, ::-1].reshape(-1).copy()
    if ownership_121 is not None:
        o_flip = np.asarray(ownership_121, dtype=np.float32).reshape(ROWS, COLS)[::-1, ::-1].reshape(-1).copy()
        return c_flip, p_flip, o_flip
    return c_flip, p_flip
