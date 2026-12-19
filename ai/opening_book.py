# -*- coding: utf-8 -*-
"""Verified 11x11 Hex opening book and Swap (Pie rule) valuation table.

Internal coordinates are ``(q, r)`` matching ``board.grid[r][q]``
(RED connects top r=0 to bottom r=10, moves first; BLUE connects left q=0 to right q=10).
Exact 180-degree symmetry ``(q, r) <-> (10 - q, 10 - r)`` is applied automatically.
"""
from hex_board import BLUE, COLS, EMPTY, RED, ROWS

# Canonical strong 11x11 opening lines jointly cross-verified by HexNetV7 Gen 5
# (RTX 5060 CUDA Graph GPU-PUCT, ~13k-14k leaves/pos) and official KataHex 2024
# (hex27x3-b18c384n2 OpenCL); see evaluation/benchmark_results/opening_book_v7_gen5_katahex_analysis.json.
# Keys: tuple of (q, r, color) move history in one canonical orientation; exact 180-degree
# mirrors are resolved automatically by _flip180_history() so every line is strictly symmetric.
_OPENING_BOOK = {
    # Ply 0: RED opens center 6F = (5, 5)
    (): (5, 5),

    # Ply 1: BLUE verified counters (KataHex 2024 acute-angle 8D / Gen 5 deep replies)
    ((5, 5, RED),): (3, 7),  # 8D (KataHex 2024 mainline counter to 6F; 180-deg mirror 4H)
    ((5, 4, RED),): (6, 3),  # after 5F -> 4G (Gen 5 #1, 4190v)
    ((4, 5, RED),): (4, 6),  # after 6E -> 7E (Gen 5 #1, 4303v)
    ((6, 4, RED),): (5, 6),  # after 5G -> 7F (Gen 5 #1, 7593v)
    ((5, 3, RED),): (5, 4),  # after 4F -> 5F (Gen 5 #1, 4390v)

    # Ply 2: RED verified continuations after 6F -> BLUE reply (180-deg mirrors auto-handled)
    ((5, 5, RED), (3, 7, BLUE)): (4, 7),  # 8D -> 8E (100% Gen 5 + KataHex agreement, 9679v, 81%)
    ((5, 5, RED), (6, 3, BLUE)): (4, 4),  # 4G -> 5E (Gen 5 #1, 7852v, 84%)
    ((5, 5, RED), (6, 4, BLUE)): (5, 4),  # 5G -> 5F (Gen 5 #1, 4964v, 78%)
    ((5, 5, RED), (5, 4, BLUE)): (6, 4),  # 5F -> 5G (100% Gen 5 + KataHex agreement, 9773v, 81%)
    ((5, 5, RED), (4, 5, BLUE)): (4, 6),  # 6E -> 7E (Gen 5 #1, 3122v, 81%)
    ((5, 5, RED), (7, 3, BLUE)): (6, 3),  # 4H -> 4G (Gen 5 #1, 10753v, 80%)
    ((5, 5, RED), (7, 4, BLUE)): (6, 6),  # 5H -> 7G (100% Gen 5 + KataHex agreement, 86%)
    ((5, 5, RED), (7, 2, BLUE)): (3, 5),  # 3H -> 6D (Gen 5 #1, 3368v, 79%)
    ((5, 5, RED), (8, 2, BLUE)): (3, 4),  # 3I -> 5D (Gen 5 #1, 5464v, 81%)
    ((5, 5, RED), (5, 3, BLUE)): (8, 2),  # 4F -> 3I (Gen 5 #1, 10192v, 83%)
    ((5, 5, RED), (4, 4, BLUE)): (8, 2),  # 5E -> 3I (Gen 5 #1, 4140v, 79%)
    ((5, 5, RED), (6, 2, BLUE)): (8, 2),  # 3G -> 3I (Gen 5 #1, 6944v, 79%)

    # Ply 3: BLUE verified mainline defenses (Gen 5 + KataHex 2024 cross-verified)
    ((5, 5, RED), (3, 7, BLUE), (4, 7, RED)): (7, 3),  # 6F 8D 8E -> 4H (KataHex mainline)
    ((5, 5, RED), (6, 3, BLUE), (7, 4, RED)): (8, 2),  # 6F 4G 5H -> 3I (100% Gen 5 + KataHex agreement)
    ((5, 5, RED), (6, 3, BLUE), (4, 4, RED)): (6, 7),  # 6F 4G 5E -> 8G (KataHex defense)
    ((5, 5, RED), (6, 3, BLUE), (8, 3, RED)): (4, 4),  # 6F 4G 4I -> 5E (KataHex defense)
    ((5, 5, RED), (6, 3, BLUE), (3, 4, RED)): (3, 3),  # 6F 4G 5D -> 4D (Gen 5 #1)
    ((5, 5, RED), (6, 3, BLUE), (7, 2, RED)): (7, 3),  # 6F 4G 3H -> 4H (Gen 5 #1)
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
    expected_player = RED if (len(hist) % 2 == 0) else BLUE
    if player != expected_player:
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
