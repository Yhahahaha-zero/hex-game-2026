# -*- coding: utf-8 -*-
"""桥型、双威胁、多威胁防守和最短路径关键点检测。"""
from collections import Counter

from ai.evaluation import (
    clone_board,
    score_moves,
    shortest_path_cells,
    two_distance_cost,
)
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


def ladder_tactical_cells(board, player):
    """检测贴边梯子（1路贴壁快道与2路平行边梯），返回 ``(boost_cells, penalty_cells)``。

    - 1路贴壁快道：对手沿己方边界线连续推进（如红沿 A/K 列、蓝沿 1/11 行）且己方在2路被牵着走时，
      优先在1路前方直接拦截，惩罚在2路继续无意义贴跟。
    - 2路平行边梯：攻击方沿距己方边界1格推进、防守方沿边界被动跟爬时，
      防守方优先提前2-3格在2路布设梯子破坏点（Ladder Breaker），避免机械跟爬到底。
    """
    _require_color(player)
    opponent = _opponent(player)
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    boost = set()
    penalty = set()

    # ---------- 1. 1 路贴壁快道拦截（红沿 q=0/q=cols-1；蓝沿 r=0/r=rows-1） ----------
    if player == BLUE and cols >= 2 and rows >= 4:
        # 红方沿左边 q=0 向上或向下直奔顶/底角，蓝方若在 q=1 贴跟则白送红方快道
        for r in range(rows):
            if grid[r][0] != RED:
                continue
            # 向上推进（r 递减）
            if r + 1 < rows and grid[r + 1][0] == RED and r - 1 >= 0 and grid[r - 1][0] == EMPTY:
                if grid[r][1] == BLUE or grid[r + 1][1] == BLUE:
                    boost.add((0, r - 1))
                    if r - 2 >= 0 and grid[r - 2][0] == EMPTY:
                        boost.add((0, r - 2))
                    if grid[r - 1][1] == EMPTY:
                        penalty.add((1, r - 1))
            # 向下推进（r 递增）
            if r - 1 >= 0 and grid[r - 1][0] == RED and r + 1 < rows and grid[r + 1][0] == EMPTY:
                if grid[r][1] == BLUE or grid[r - 1][1] == BLUE:
                    boost.add((0, r + 1))
                    if r + 2 < rows and grid[r + 2][0] == EMPTY:
                        boost.add((0, r + 2))
                    if grid[r + 1][1] == EMPTY:
                        penalty.add((1, r + 1))
        # 红方沿右边 q=cols-1 推进
        last_c = cols - 1
        for r in range(rows):
            if grid[r][last_c] != RED:
                continue
            if r + 1 < rows and grid[r + 1][last_c] == RED and r - 1 >= 0 and grid[r - 1][last_c] == EMPTY:
                if grid[r][last_c - 1] == BLUE or grid[r + 1][last_c - 1] == BLUE:
                    boost.add((last_c, r - 1))
                    if r - 2 >= 0 and grid[r - 2][last_c] == EMPTY:
                        boost.add((last_c, r - 2))
                    if grid[r - 1][last_c - 1] == EMPTY:
                        penalty.add((last_c - 1, r - 1))
            if r - 1 >= 0 and grid[r - 1][last_c] == RED and r + 1 < rows and grid[r + 1][last_c] == EMPTY:
                if grid[r][last_c - 1] == BLUE or grid[r - 1][last_c - 1] == BLUE:
                    boost.add((last_c, r + 1))
                    if r + 2 < rows and grid[r + 2][last_c] == EMPTY:
                        boost.add((last_c, r + 2))
                    if grid[r + 1][last_c - 1] == EMPTY:
                        penalty.add((last_c - 1, r + 1))

    elif player == RED and rows >= 2 and cols >= 4:
        # 蓝方沿顶边 r=0 或底边 r=rows-1 推进
        for r_wall, r_inner in ((0, 1), (rows - 1, rows - 2)):
            for q in range(cols):
                if grid[r_wall][q] != BLUE:
                    continue
                if q + 1 < cols and grid[r_wall][q + 1] == BLUE and q - 1 >= 0 and grid[r_wall][q - 1] == EMPTY:
                    if grid[r_inner][q] == RED or grid[r_inner][q + 1] == RED:
                        boost.add((q - 1, r_wall))
                        if q - 2 >= 0 and grid[r_wall][q - 2] == EMPTY:
                            boost.add((q - 2, r_wall))
                        if grid[r_inner][q - 1] == EMPTY:
                            penalty.add((q - 1, r_inner))
                if q - 1 >= 0 and grid[r_wall][q - 1] == BLUE and q + 1 < cols and grid[r_wall][q + 1] == EMPTY:
                    if grid[r_inner][q] == RED or grid[r_inner][q - 1] == RED:
                        boost.add((q + 1, r_wall))
                        if q + 2 < cols and grid[r_wall][q + 2] == EMPTY:
                            boost.add((q + 2, r_wall))
                        if grid[r_inner][q + 1] == EMPTY:
                            penalty.add((q + 1, r_inner))

    # ---------- 2. 2 路平行边梯：提前在 2 路布设梯子破坏点（Ladder Breaker） ----------
    if player == BLUE and rows >= 3 and cols >= 5:
        # 底边红 2 路 r=rows-2 向右推、蓝在 r=rows-1 跟爬
        r2, r1 = rows - 2, rows - 1
        for q in range(1, cols - 2):
            if (grid[r2][q] == RED and grid[r1][q] == BLUE and grid[r1][q - 1] == BLUE
                    and grid[r2][q + 1] == EMPTY and grid[r1][q + 1] == EMPTY):
                # 仅当连续 >=2 格已经形成梯子推挤时才提前跳断
                if grid[r2][q - 1] == RED:
                    boost.add((q + 1, r2))
                    if q + 2 < cols and grid[r2][q + 2] == EMPTY:
                        boost.add((q + 2, r2))
                    penalty.add((q + 1, r1))
        # 顶边红 2 路 r=1 向左推、蓝在 r=0 跟爬
        for q in range(2, cols - 1):
            if (grid[1][q] == RED and grid[0][q] == BLUE and grid[0][q + 1] == BLUE
                    and grid[1][q - 1] == EMPTY and grid[0][q - 1] == EMPTY):
                if grid[1][q + 1] == RED:
                    boost.add((q - 1, 1))
                    if q - 2 >= 0 and grid[1][q - 2] == EMPTY:
                        boost.add((q - 2, 1))
                    penalty.add((q - 1, 0))

    elif player == RED and cols >= 3 and rows >= 5:
        # 右边蓝 2 路 q=cols-2 向下推、红在 q=cols-1 跟爬
        c2, c1 = cols - 2, cols - 1
        for r in range(1, rows - 2):
            if (grid[r][c2] == BLUE and grid[r][c1] == RED and grid[r - 1][c1] == RED
                    and grid[r + 1][c2] == EMPTY and grid[r + 1][c1] == EMPTY):
                if grid[r - 1][c2] == BLUE:
                    boost.add((c2, r + 1))
                    if r + 2 < rows and grid[r + 2][c2] == EMPTY:
                        boost.add((c2, r + 2))
                    penalty.add((c1, r + 1))
        # 左边蓝 2 路 q=1 向上推、红在 q=0 跟爬
        for r in range(2, rows - 1):
            if (grid[r][1] == BLUE and grid[r][0] == RED and grid[r + 1][0] == RED
                    and grid[r - 1][1] == EMPTY and grid[r - 1][0] == EMPTY):
                if grid[r + 1][1] == BLUE:
                    boost.add((1, r - 1))
                    if r - 2 >= 0 and grid[r - 2][1] == EMPTY:
                        boost.add((1, r - 2))
                    penalty.add((0, r - 1))

    penalty -= boost
    return boost, penalty


def critical_cut_cells(board, player, candidates=None, limit=8):
    """基于 Two-Distance 识别“一旦让对手先占就会导致己方彻底断路或距离暴涨”的关键救命点。

    只读原棋盘，在轻量副本上试下前 ``limit`` 个候选格，耗时控制在 ~1-2 ms 内。
    返回 ``dict[(q, r), float]``，值为危急加分权重。
    """
    _require_color(player)
    opponent = _opponent(player)
    base_own = two_distance_cost(board, player)
    base_opp = two_distance_cost(board, opponent)
    if base_own == float("inf") or base_own == 0 or base_opp == 0:
        return {}

    if candidates is None:
        own_path = set(shortest_path_cells(board, player))
        opp_path = set(shortest_path_cells(board, opponent))
        pool = list(own_path & opp_path) + [
            c for c in own_path if c not in opp_path
        ] + [c for c in opp_path if c not in own_path]
    else:
        pool = list(candidates)

    seen = set()
    probe = []
    for cell in pool:
        if cell in seen or not board.is_empty(*cell):
            continue
        seen.add(cell)
        probe.append(cell)
        if len(probe) >= limit:
            break

    if not probe:
        return {}

    trial = clone_board(board)
    grid = trial.grid
    alerts = {}
    for q, r in probe:
        # 若对手抢占此格，观察己方 Two-Distance 是否断路或暴增
        grid[r][q] = opponent
        after_own = two_distance_cost(trial, player)
        after_opp = two_distance_cost(trial, opponent)
        grid[r][q] = EMPTY

        urgency = 0.0
        if after_own == float("inf"):
            urgency += 6.0
        elif after_own - base_own >= 3:
            urgency += 1.2 * (after_own - base_own)

        if base_opp < float("inf") and base_opp - after_opp >= 3:
            urgency += 0.9 * (base_opp - after_opp)
        if after_opp <= 2 and base_opp > 2:
            urgency += 3.0

        if urgency > 0.0:
            alerts[(q, r)] = round(urgency, 3)
    return alerts


def find_pairing_win_path(board, player, max_nodes=256):
    """检测 ``player`` 是否已拥有两两载体不相交的 2 空格虚连接必胜链（配对策略证明）。

    使用严格数学定理（Shannon Pairing Strategy）：
    - 同色相邻棋子组成 0 代价连通块节点；
    - 两块之间若存在空位对 ``{p1, p2}`` 均为空的标准石桥或 2 路贴边桥，则连一条带载体掩码的边；
    - 若能从起始边界到目标边界找到一条所有 2 格载体两两不相交的路径，则无论对手如何落子，
      只要对手踩入任一载体对就立即回应另一格，即可 100% 保证最终物理连通获胜。

    返回 ``tuple[tuple[tuple[int, int], ...], ...]``（各段 2 格载体）或 ``None``；
    若已物理连通，返回空元组 ``()``。
    """
    _require_color(player)
    grid = board.grid
    rows = len(grid)
    cols = len(grid[0])
    total = rows * cols
    neighbors = tuple(
        tuple(
            (r + dr) * cols + (q + dq)
            for dq, dr in RING_DIRS
            if 0 <= q + dq < cols and 0 <= r + dr < rows
        )
        for r in range(rows)
        for q in range(cols)
    )

    # 1. 合并 player 的物理连通块
    group_of = [-1] * total
    num_groups = 0
    for idx in range(total):
        r, q = divmod(idx, cols)
        if grid[r][q] != player or group_of[idx] != -1:
            continue
        stack = [idx]
        group_of[idx] = num_groups
        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
                nr, nq = divmod(nb, cols)
                if grid[nr][nq] == player and group_of[nb] == -1:
                    group_of[nb] = num_groups
                    stack.append(nb)
        num_groups += 1

    if num_groups == 0:
        return None

    start_node = num_groups
    goal_node = num_groups + 1
    node_count = num_groups + 2
    adj = [{} for _ in range(node_count)]

    def add_edge(u, v, mask):
        if u == v:
            return
        pair_set = adj[u].setdefault(v, set())
        pair_set.add(mask)
        rev_set = adj[v].setdefault(u, set())
        rev_set.add(mask)

    # 2. 边界直连（0 代价）
    start_touched = set()
    goal_touched = set()
    if player == RED:
        for q in range(cols):
            g_top = group_of[q]
            if g_top != -1:
                start_touched.add(g_top)
            g_bot = group_of[(rows - 1) * cols + q]
            if g_bot != -1:
                goal_touched.add(g_bot)
    else:
        for r in range(rows):
            g_left = group_of[r * cols]
            if g_left != -1:
                start_touched.add(g_left)
            g_right = group_of[r * cols + (cols - 1)]
            if g_right != -1:
                goal_touched.add(g_right)

    if start_touched & goal_touched:
        return ()
    for g in start_touched:
        add_edge(start_node, g, 0)
    for g in goal_touched:
        add_edge(g, goal_node, 0)

    # 3. 2 路贴边桥（完整双空位载体）
    if player == RED:
        if rows >= 2:
            for q in range(cols - 1):
                g = group_of[cols + q]
                if g != -1 and grid[0][q] == EMPTY and grid[0][q + 1] == EMPTY:
                    add_edge(start_node, g, (1 << q) | (1 << (q + 1)))
            for q in range(1, cols):
                g = group_of[(rows - 2) * cols + q]
                if g != -1 and grid[rows - 1][q] == EMPTY and grid[rows - 1][q - 1] == EMPTY:
                    p1 = (rows - 1) * cols + q
                    p2 = (rows - 1) * cols + (q - 1)
                    add_edge(g, goal_node, (1 << p1) | (1 << p2))
    else:
        if cols >= 2:
            for r in range(rows - 1):
                g = group_of[r * cols + 1]
                if g != -1 and grid[r][0] == EMPTY and grid[r + 1][0] == EMPTY:
                    p1 = r * cols
                    p2 = (r + 1) * cols
                    add_edge(start_node, g, (1 << p1) | (1 << p2))
            for r in range(1, rows):
                g = group_of[r * cols + (cols - 2)]
                if g != -1 and grid[r][cols - 1] == EMPTY and grid[r - 1][cols - 1] == EMPTY:
                    p1 = r * cols + (cols - 1)
                    p2 = (r - 1) * cols + (cols - 1)
                    add_edge(g, goal_node, (1 << p1) | (1 << p2))

    # 4. 标准石桥（两个己子间 2 个公共空位）
    for r in range(rows):
        for q in range(cols):
            if grid[r][q] != player:
                continue
            g1 = group_of[r * cols + q]
            for (dq, dr), (c1q, c1r), (c2q, c2r) in BRIDGE_PATTERNS:
                tq, tr = q + dq, r + dr
                if not (0 <= tq < cols and 0 <= tr < rows):
                    continue
                if grid[tr][tq] != player:
                    continue
                g2 = group_of[tr * cols + tq]
                if g1 == g2:
                    continue
                if grid[r + c1r][q + c1q] == EMPTY and grid[r + c2r][q + c2q] == EMPTY:
                    p1 = (r + c1r) * cols + (q + c1q)
                    p2 = (r + c2r) * cols + (q + c2q)
                    add_edge(g1, g2, (1 << p1) | (1 << p2))

    if not adj[start_node] or not adj[goal_node]:
        return None

    # 5. 从 GOAL 反向 BFS 获取最短虚连接跳数，用于剪枝与启发排序
    dist_to_goal = [-1] * node_count
    dist_to_goal[goal_node] = 0
    queue = [goal_node]
    q_head = 0
    while q_head < len(queue):
        cur = queue[q_head]
        q_head += 1
        nd = dist_to_goal[cur] + 1
        for nxt in adj[cur]:
            if dist_to_goal[nxt] == -1:
                dist_to_goal[nxt] = nd
                queue.append(nxt)

    if dist_to_goal[start_node] == -1:
        return None

    # 6. 有界 DFS 查找两两载体不相交的必胜路径
    visited_groups = 1 << start_node
    used_mask = 0
    path_masks = []
    expanded = 0

    def dfs(u):
        nonlocal expanded, visited_groups, used_mask
        if u == goal_node:
            return True
        expanded += 1
        if expanded > max_nodes:
            return False
        ordered_neighbors = sorted(
            (nxt for nxt in adj[u] if dist_to_goal[nxt] != -1 and not ((visited_groups >> nxt) & 1)),
            key=lambda nxt: (dist_to_goal[nxt], nxt),
        )
        for nxt in ordered_neighbors:
            for mask in adj[u][nxt]:
                if mask & used_mask:
                    continue
                prev_visited = visited_groups
                prev_used = used_mask
                visited_groups |= 1 << nxt
                used_mask |= mask
                if mask:
                    path_masks.append(mask)
                if dfs(nxt):
                    return True
                if mask:
                    path_masks.pop()
                visited_groups = prev_visited
                used_mask = prev_used
        return False

    if not dfs(start_node):
        return None

    carriers = []
    for mask in path_masks:
        pair = []
        m = mask
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            r, q = divmod(idx, cols)
            pair.append((q, r))
            m ^= lsb
        carriers.append(tuple(pair))
    return tuple(carriers)


def has_pairing_win(board, player, max_nodes=256):
    """若 ``player`` 拥有严格两两不相交的 2 格桥/2路边桥配对必胜链则返回 True。"""
    return find_pairing_win_path(board, player, max_nodes=max_nodes) is not None


def find_vc_winning_move(board, player, candidates=None, max_checks=24):
    """在候选集中查找可一步建立严格配对策略必胜链（Virtual Connection Win）的着法。

    注意：调用方应先检查即时物理胜与紧急防守。返回 ``(q, r)`` 或 ``None``。
    """
    _require_color(player)
    if has_pairing_win(board, player):
        return None
    if candidates is None:
        moves = board.legal_moves()
    else:
        moves = list(candidates)

    trial = clone_board(board)
    checked = 0
    for q, r in moves:
        if checked >= max_checks:
            break
        if not trial.in_range(q, r) or not trial.is_empty(q, r):
            continue
        checked += 1
        trial.grid[r][q] = player
        if find_pairing_win_path(trial, player, max_nodes=128) is not None:
            trial.grid[r][q] = EMPTY
            return (q, r)
        trial.grid[r][q] = EMPTY
    return None


def pairing_defense_cells(board, player, max_nodes=256):
    """若对手已建立配对必胜链或即将通过单步桥接连通，返回关键载体干扰点集合。"""
    _require_color(player)
    opponent = _opponent(player)
    carriers = find_pairing_win_path(board, opponent, max_nodes=max_nodes)
    if not carriers:
        return set()
    cells = set()
    for pair in carriers:
        cells.update(pair)
    return cells
