# -*- coding: utf-8 -*-
"""Verified 11x11 Hex opening book and Swap (Pie rule) valuation table.

Internal coordinates are ``(q, r)`` matching ``board.grid[r][q]``
(RED connects top r=0 to bottom r=10, moves first; BLUE connects left q=0 to right q=10).
Exact 180-degree symmetry ``(q, r) <-> (10 - q, 10 - r)`` is applied automatically.
"""
from hex_board import BLUE, COLS, EMPTY, RED, ROWS

# Canonical strong 11x11 opening lines verified by HexNetV7 Gen 2 (RTX 5060 GPU-PUCT,
# 15k-24k neural leaves per position; see evaluation/benchmark_results/opening_book_v7_gen2_analysis.json).
# Keys: tuple of (q, r, color) move history in one canonical orientation; exact 180-degree
# mirrors are resolved automatically by _flip180_history() so every line is strictly symmetric.
_OPENING_BOOK = {
    # Ply 0: RED opens center 6F = (5, 5)
    (): (5, 5),

    # Ply 1: BLUE verified counters to RED openings
    ((5, 5, RED),): (6, 3),  # 4G (classic acute-angle defense, wr=28.5%)
    ((5, 4, RED),): (6, 7),  # after 5F -> 8G (wr=32.5%)
    ((4, 5, RED),): (3, 2),  # after 6E -> 3D (wr=28.4%)
    ((6, 4, RED),): (3, 2),  # after 5G -> 3D (wr=33.4%)
    ((5, 3, RED),): (3, 2),  # after 4F -> 3D (wr=35.8%)

    # Ply 2: RED verified continuations after 6F -> BLUE reply (180-deg mirrors auto-handled)
    ((5, 5, RED), (6, 3, BLUE)): (7, 4),  # 4G -> 5H (78.0%)
    ((5, 5, RED), (6, 4, BLUE)): (3, 6),  # 5G -> 7D (75.9%)
    ((5, 5, RED), (5, 4, BLUE)): (6, 4),  # 5F -> 5G (73.6%)
    ((5, 5, RED), (4, 5, BLUE)): (6, 3),  # 6E -> 4G (82.7%)
    ((5, 5, RED), (7, 3, BLUE)): (6, 3),  # 4H -> 4G (80.8%)
    ((5, 5, RED), (7, 4, BLUE)): (6, 3),  # 5H -> 4G (83.2%)
    ((5, 5, RED), (7, 2, BLUE)): (9, 1),  # 3H -> 2J (77.1%)
    ((5, 5, RED), (8, 2, BLUE)): (6, 2),  # 3I -> 3G (78.3%)
    ((5, 5, RED), (5, 3, BLUE)): (9, 1),  # 4F -> 2J (77.2%)
    ((5, 5, RED), (4, 4, BLUE)): (3, 4),  # 5E -> 5D (75.6%)

    # Ply 3: BLUE verified mainline defenses after 6F -> 4G -> RED top-5 continuations
    ((5, 5, RED), (6, 3, BLUE), (7, 4, RED)): (8, 2),  # 5H -> 3I
    ((5, 5, RED), (6, 3, BLUE), (4, 4, RED)): (5, 2),  # 5E -> 3F
    ((5, 5, RED), (6, 3, BLUE), (8, 3, RED)): (4, 4),  # 4I -> 5E
    ((5, 5, RED), (6, 3, BLUE), (3, 4, RED)): (3, 3),  # 5D -> 4D
    ((5, 5, RED), (6, 3, BLUE), (7, 2, RED)): (9, 1),  # 3H -> 2J
}

# Swap (Pie rule) 11x11 first-move valuation table:
# Cells where RED's first move is strong enough that BLUE should SWAP.
# In standard 11x11 Hex theory, central band & near-center rows are swap-worthy,
# while extreme corners/acute edge rim cells (e.g. a1, k11, a2, b1) should NOT be swapped.
_NO_SWAP_FIRST_MOVES = frozenset({
    # Acute corners & extreme obtuse-far rim cells that are weak openings for RED
    (0, 0), (10, 10),
    (1, 0), (0, 1), (9, 10), (10, 9),
    (2, 0), (0, 2), (8, 10), (10, 8),
    (3, 0), (0, 3), (7, 10), (10, 7),
    (4, 0), (6, 10),
    (10, 0), (0, 10),  # obtuse corners are too weak for RED to keep
    (9, 0), (1, 10),
    (0, 9), (10, 1),
    (0, 8), (10, 2),
    (1, 1), (9, 9),
})


def _flip180_history(history):
    return tuple((COLS - 1 - q, ROWS - 1 - r, c) for q, r, c in history)


def lookup_opening_move(board, player):
    """Return a verified opening book move ``(q, r)`` or ``None``."""
    hist = tuple(board.history)
    if len(hist) > 3:
        return None
    mv = _OPENING_BOOK.get(hist)
    if mv is not None and board.is_empty(*mv):
        return mv
    flipped = _flip180_history(hist)
    mv_f = _OPENING_BOOK.get(flipped)
    if mv_f is not None:
        cand = (COLS - 1 - mv_f[0], ROWS - 1 - mv_f[1])
        if board.is_empty(*cand):
            return cand
    return None


def should_swap_first_move(q, r):
    """Return True if BLUE should invoke Swap (Pie rule) after RED opens at ``(q, r)``."""
    if not (0 <= q < COLS and 0 <= r < ROWS):
        raise ValueError(f"illegal coordinate: {(q, r)!r}")
    return (q, r) not in _NO_SWAP_FIRST_MOVES
