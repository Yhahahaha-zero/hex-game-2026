# -*- coding: utf-8 -*-
"""桥型、双威胁、多威胁防守和最短路径关键点检测。"""
from collections import Counter

from ai.evaluation import clone_board, score_moves, shortest_path_cells
from hex_ai import winning_moves
from hex_board import BLUE, EMPTY, RED


BRIDGE_WEIGHT = 0.5
DOUBLE_BRIDGE_WEIGHT = 1.0
MUSTPLAY_WEIGHT = 2.0
BOUNDARY_BRIDGE_WEIGHT = 0.3

# 按顺时针环绕 (q, r) 的 6 个邻接方向（相邻项互为共边邻居）
RING_DIRS = ((0, -1), (1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0))

# 标准双空格桥的 6 组 (目标锚点偏移, 公共桥格1偏移, 公共桥格2偏移)
BRIDGE_PATTERNS = (
    ((1, -2), (0, -1), (1, -1)),
    ((2, -1), (1, -1), (1, 0)),
    ((1, 1), (1, 0), (0, 1)),
    ((-1, 2), (0, 1), (-1, 1)),
    ((-2, 1), (-1, 1), (-1, 0)),
    ((-1, -1), (-1, 0), (0, -1)),
)


def _require_color(player):
    if player not in (RED, BLUE):
        raise ValueError(f"非法颜色编号: {player!r}")


def _opponent(player):
    return BLUE if player == RED else RED


def hex_distance(a, b):
    """两个轴向坐标之间的六边形距离。"""
    dq = a[0] - b[0]
    dr = a[1] - b[1]
    return (abs(dq) + abs(dr) + abs(dq + dr)) // 2


def _stones(board, player):
    return [
        (q, r)
        for r in range(len(board.grid))
        for q in range(len(board.grid[0]))
        if board.grid[r][q] == player
    ]


def find_bridge_states(board, player):
    """Return standard bridges and one-blocked mustplay states."""
    _require_color(player)
    opponent = _opponent(player)
    stones = _stones(board, player)
    states = []
    for index, first in enumerate(stones):
        first_neighbors = set(board.neighbors(*first))
        for second in stones[index + 1:]:
            if hex_distance(first, second) != 2:
                continue
            common = sorted(first_neighbors & set(board.neighbors(*second)))
            if len(common) != 2:
                continue
            empty = tuple(cell for cell in common if board.is_empty(*cell))
            blocked = tuple(
                cell for cell in common
                if board.grid[cell[1]][cell[0]] == opponent
            )
            if len(empty) == 2:
                kind = "bridge"
            elif len(empty) == 1 and len(blocked) == 1:
                kind = "mustplay"
            else:
                continue
            states.append({
                "anchors": (first, second),
                "cells": tuple(common),
                "empty": empty,
                "blocked": blocked,
                "kind": kind,
            })
    return states


def find_bridges(board, player):
    """Return standard two-empty bridges as (anchor, anchor, empty_cells)."""
    return [
        (state["anchors"][0], state["anchors"][1], state["empty"])
        for state in find_bridge_states(board, player)
        if state["kind"] == "bridge"
    ]


def bridge_mustplay_cells(board, player):
    """Return the remaining bridge cell after the opponent takes its partner."""
    return {
        state["empty"][0]
        for state in find_bridge_states(board, player)
        if state["kind"] == "mustplay" and len(state["empty"]) == 1
    }


def bridge_participation(board, player):
    """Count how many bridges and mustplay states each empty cell involves."""
    participation = Counter()
    for state in find_bridge_states(board, player):
        for cell in state["empty"]:
            participation[cell] += 1
    return participation


def double_bridge_cells(board, player):
    """Simplified double bridge: a candidate participating in two or more bridges."""
    return {
        cell for cell, count in bridge_participation(board, player).items()
        if count >= 2
    }


def boundary_bridge_bonus(board, q, r, player):
    """Small bonus for a bridge point next to an own stone near a target edge."""
    rows = len(board.grid)
    cols = len(board.grid[0])
    if player == RED:
        near_target = r in (0, 1, rows - 2, rows - 1)
    else:
        near_target = q in (0, 1, cols - 2, cols - 1)
    if not near_target:
        return 0.0
    has_own_neighbor = any(
        board.grid[nr][nq] == player
        for nq, nr in board.neighbors(q, r)
    )
    return BOUNDARY_BRIDGE_WEIGHT if has_own_neighbor else 0.0


def bridge_score_map(board, player):
    """Weighted bridge scores; tactical decisions remain higher priority."""
    scores = Counter()
    participation = Counter()
    for state in find_bridge_states(board, player):
        weight = BRIDGE_WEIGHT if state["kind"] == "bridge" else MUSTPLAY_WEIGHT
        for cell in state["empty"]:
            scores[cell] += weight
            participation[cell] += 1

    for cell, count in participation.items():
        if count >= 2:
            scores[cell] += DOUBLE_BRIDGE_WEIGHT * (count - 1)
    return dict(scores)


def bridge_move_bonus(board, player):
    """Compatibility wrapper returning weighted bridge scores."""
    return Counter(bridge_score_map(board, player))


def opponent_threats(board, player):
    """返回对手下一步可以立即获胜的全部空位，顺序固定。"""
    _require_color(player)
    return tuple(sorted(winning_moves(board, _opponent(player))))


def creates_double_threat(board, q, r=None, player=None):
    """落下 (q, r) 后，己方是否出现两个以上不同的下一步获胜点。

    兼容旧调用 creates_double_threat(board, move, player)。
    """
    if player is None:
        player = r
        q, r = q
    _require_color(player)
    if not board.in_range(q, r) or not board.is_empty(q, r):
        return False

    trial = clone_board(board)
    trial.place(q, r, player)
    return len(winning_moves(trial, player)) >= 2


def creates_double_threat_move(board, move, player):
    """元组坐标版本的兼容接口。"""
    return creates_double_threat(board, move[0], move[1], player)


def find_double_threat_moves(board, player, candidates=None):
    """返回能创造双威胁的候选点，按坐标稳定排序。"""
    _require_color(player)
    moves = board.legal_moves() if candidates is None else candidates
    return sorted(
        (q, r)
        for q, r in moves
        if board.in_range(q, r)
        and board.is_empty(q, r)
        and creates_double_threat(board, q, r, player)
    )


def block_multiple_threats(board, player):
    """对手存在多个一步获胜点时，选择防守价值最高的单步。"""
    _require_color(player)
    threats = opponent_threats(board, player)
    if not threats:
        return None
    if len(threats) == 1:
        return threats[0]

    opponent = _opponent(player)
    best_move = None
    best_key = None
    for move in sorted(board.legal_moves()):
        trial = clone_board(board)
        trial.place(move[0], move[1], player)
        if trial.has_won(player):
            return move

        remaining = len(opponent_threats(trial, player))
        own_followups = len(winning_moves(trial, player))
        blocked = len(threats) - remaining
        score = 100.0 * blocked + 20.0 * own_followups - 30.0 * remaining
        key = (score, -hex_distance(move, (5, 5)), -move[0], -move[1])
        if best_key is None or key > best_key:
            best_key = key
            best_move = move

    return best_move


def opponent_double_threat_replies(board, player, replies=None, limit=20):
    """返回对手下一步能形成双威胁的高分候选，用于有限两层检查。"""
    _require_color(player)
    opponent = _opponent(player)
    immediate = winning_moves(board, opponent)
    if immediate:
        return tuple(sorted(immediate))

    moves = board.legal_moves(opponent) if replies is None else replies
    moves = [
        (q, r)
        for q, r in moves
        if board.in_range(q, r) and board.is_empty(q, r)
    ]
    if not moves:
        return ()

    scores = score_moves(board, opponent, moves)
    ordered = sorted(
        scores,
        key=lambda move: (-scores[move], move[0], move[1]),
    )[:max(1, int(limit))]
    return tuple(
        move for move in ordered
        if creates_double_threat(board, move[0], move[1], opponent)
    )


def shortest_path_key_weights(board, player):
    """返回空位作为双方最短路径关键点的权重，2 表示同时涉及攻防。"""
    _require_color(player)
    weights = Counter()
    for color in (player, _opponent(player)):
        for q, r in shortest_path_cells(board, color):
            if board.is_empty(q, r):
                weights[(q, r)] += 1
    return dict(weights)


def shortest_path_key_cells(board, player):
    """返回己方和对手最短路径上的空位集合。"""
    return set(shortest_path_key_weights(board, player))


def key_path_cells(board, player):
    """兼容旧接口。"""
    return shortest_path_key_cells(board, player)


def _ring_colors(grid, q, r, rows, cols):
    """返回非角空位 (q, r) 顺时针 6 邻格的颜色（越界边映射为对应边界颜色）。"""
    ring = []
    for dq, dr in RING_DIRS:
        nq, nr = q + dq, r + dr
        if 0 <= nq < cols and 0 <= nr < rows:
            ring.append(grid[nr][nq])
        elif nr < 0 or nr >= rows:
            ring.append(RED)
        else:
            ring.append(BLUE)
    return ring


def is_dead_cell(board, q, r):
    """基于 Hex 局部 6 邻环定理判断空位 (q, r) 是否为死格（对双方连通均无贡献）。

    四个角格保守不剪枝，避免误判双边归属。
    """
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    if not (0 <= q < cols and 0 <= r < rows) or grid[r][q] != EMPTY:
        return False
    if (q in (0, cols - 1)) and (r in (0, rows - 1)):
        return False

    ring = _ring_colors(grid, q, r, rows, cols)
    for i in range(6):
        a = ring[i]
        if a == EMPTY:
            continue
        b = ring[(i + 1) % 6]
        c = ring[(i + 2) % 6]
        d = ring[(i + 3) % 6]
        e = ring[(i + 4) % 6]
        # 模式 A：同色 4 连邻
        if a == b == c == d:
            return True
        # 模式 B：同色 3 连邻 + 正对格为异色
        if a == b == c and e != EMPTY and e != a:
            return True
        # 模式 C：对侧 2 连同色 + 2 连异色
        if a == b and d != EMPTY and d == e and d != a:
            return True
    return False


def dead_cells(board):
    """返回棋盘上所有可证明的局部死格集合。"""
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    return {
        (q, r)
        for r in range(rows)
        for q in range(cols)
        if grid[r][q] == EMPTY and is_dead_cell(board, q, r)
    }


def edge_bridge_mustplay_cells(board, player):
    """检测 2 路贴边桥（距己方边界 1 格的棋子）被对手侵入一翼后的必防保边点。"""
    _require_color(player)
    opponent = _opponent(player)
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    mustplay = set()

    if player == RED:
        # 顶边 2 路 (q, 1) -> 顶边双翼 (q, 0), (q + 1, 0)
        if rows >= 2:
            for q in range(cols - 1):
                if grid[1][q] == RED:
                    v1, v2 = grid[0][q], grid[0][q + 1]
                    if v1 == opponent and v2 == EMPTY:
                        mustplay.add((q + 1, 0))
                    elif v2 == opponent and v1 == EMPTY:
                        mustplay.add((q, 0))
        # 底边 2 路 (q, rows - 2) -> 底边双翼 (q, rows - 1), (q - 1, rows - 1)
        if rows >= 2:
            for q in range(1, cols):
                if grid[rows - 2][q] == RED:
                    v1, v2 = grid[rows - 1][q], grid[rows - 1][q - 1]
                    if v1 == opponent and v2 == EMPTY:
                        mustplay.add((q - 1, rows - 1))
                    elif v2 == opponent and v1 == EMPTY:
                        mustplay.add((q, rows - 1))
    else:
        # 左边 2 路 (1, r) -> 左边双翼 (0, r), (0, r + 1)
        if cols >= 2:
            for r in range(rows - 1):
                if grid[r][1] == BLUE:
                    v1, v2 = grid[r][0], grid[r + 1][0]
                    if v1 == opponent and v2 == EMPTY:
                        mustplay.add((0, r + 1))
                    elif v2 == opponent and v1 == EMPTY:
                        mustplay.add((0, r))
        # 右边 2 路 (cols - 2, r) -> 右边双翼 (cols - 1, r), (cols - 1, r - 1)
        if cols >= 2:
            for r in range(1, rows):
                if grid[r][cols - 2] == BLUE:
                    v1, v2 = grid[r][cols - 1], grid[r - 1][cols - 1]
                    if v1 == opponent and v2 == EMPTY:
                        mustplay.add((cols - 1, r - 1))
                    elif v2 == opponent and v1 == EMPTY:
                        mustplay.add((cols - 1, r))
    return mustplay


def edge3_bridge_mustplay_cells(board, player):
    """检测 3 路连边模板（距己方边界 2 格）被对手侵入一侧后的保边反击点。"""
    _require_color(player)
    opponent = _opponent(player)
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    mustplay = set()

    if player == RED and rows >= 3:
        # 顶边 3 路 (q, 2)：左翼 (q,1)/(q,0)，中 (q+1,0)，右翼 (q+1,1)/(q+2,0)
        for q in range(cols - 2):
            if grid[2][q] != RED or grid[0][q + 1] != EMPTY:
                continue
            a, c0 = grid[1][q], grid[0][q]
            b, c2 = grid[1][q + 1], grid[0][q + 2]
            if (a == opponent or c0 == opponent) and b == EMPTY and c2 == EMPTY:
                mustplay.add((q + 1, 1))
            if (b == opponent or c2 == opponent) and a == EMPTY and c0 == EMPTY:
                mustplay.add((q, 1))
        # 底边 3 路 (q, rows - 3)
        r_anc, r1, r0 = rows - 3, rows - 2, rows - 1
        for q in range(2, cols):
            if grid[r_anc][q] != RED or grid[r0][q - 1] != EMPTY:
                continue
            a, c0 = grid[r1][q], grid[r0][q]
            b, c2 = grid[r1][q - 1], grid[r0][q - 2]
            if (a == opponent or c0 == opponent) and b == EMPTY and c2 == EMPTY:
                mustplay.add((q - 1, r1))
            if (b == opponent or c2 == opponent) and a == EMPTY and c0 == EMPTY:
                mustplay.add((q, r1))
    elif player == BLUE and cols >= 3:
        # 左边 3 路 (2, r)
        for r in range(rows - 2):
            if grid[r][2] != BLUE or grid[r + 1][0] != EMPTY:
                continue
            a, c0 = grid[r][1], grid[r][0]
            b, c2 = grid[r + 1][1], grid[r + 2][0]
            if (a == opponent or c0 == opponent) and b == EMPTY and c2 == EMPTY:
                mustplay.add((1, r + 1))
            if (b == opponent or c2 == opponent) and a == EMPTY and c0 == EMPTY:
                mustplay.add((1, r))
        # 右边 3 路 (cols - 3, r)
        c_anc, c1, c0_idx = cols - 3, cols - 2, cols - 1
        for r in range(2, rows):
            if grid[r][c_anc] != BLUE or grid[r - 1][c0_idx] != EMPTY:
                continue
            a, c0 = grid[r][c1], grid[r][c0_idx]
            b, c2 = grid[r - 1][c1], grid[r - 2][c0_idx]
            if (a == opponent or c0 == opponent) and b == EMPTY and c2 == EMPTY:
                mustplay.add((c1, r - 1))
            if (b == opponent or c2 == opponent) and a == EMPTY and c0 == EMPTY:
                mustplay.add((c1, r))
    return mustplay


def bridge_extension_cells(board, player):
    """返回从己方已有棋子出发可一步架设完整双空格桥的跳格延伸点集合。"""
    _require_color(player)
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    extensions = set()
    for r in range(rows):
        row = grid[r]
        for q in range(cols):
            if row[q] != player:
                continue
            for (dq, dr), (c1q, c1r), (c2q, c2r) in BRIDGE_PATTERNS:
                tq, tr = q + dq, r + dr
                if not (0 <= tq < cols and 0 <= tr < rows):
                    continue
                if grid[tr][tq] != EMPTY:
                    continue
                if grid[r + c1r][q + c1q] == EMPTY and grid[r + c2r][q + c2q] == EMPTY:
                    extensions.add((tq, tr))
    return extensions
