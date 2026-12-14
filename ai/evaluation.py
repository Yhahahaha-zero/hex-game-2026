# -*- coding: utf-8 -*-
"""Hex 连通距离、最短路径和候选点评分。

距离采用 0-1 BFS：己方棋子代价为 0，空位代价为 1，对手棋子不可通行。
所有计算只读取棋盘；候选点评分在独立网格副本上试下。
"""
from collections import deque
from functools import lru_cache
import heapq

from hex_board import BLUE, DIRS, EMPTY, HexBoard, RED


INF = float("inf")
OWN_WEIGHT = 3.0
BLOCK_WEIGHT = 2.0
WIN_SCORE = 100_000.0
DIRECTIONS = DIRS


def clone_board(board):
    """轻量复制 HexBoard，供 AI 试下使用。"""
    if hasattr(board, "clone"):
        return board.clone()
    copied = HexBoard()
    copied.grid = [row[:] for row in board.grid]
    copied.history = list(board.history)
    return copied


def _require_color(player):
    if player not in (RED, BLUE):
        raise ValueError(f"非法颜色编号: {player!r}")


def _grid_size(grid):
    if not grid or not grid[0]:
        raise ValueError("棋盘不能为空")
    rows = len(grid)
    cols = len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("棋盘行长度不一致")
    return rows, cols


@lru_cache(maxsize=None)
def _neighbor_table(rows, cols):
    """返回扁平索引到邻居扁平索引的缓存表。"""
    table = []
    for row in range(rows):
        for col in range(cols):
            neighbors = []
            for delta_col, delta_row in DIRECTIONS:
                next_col = col + delta_col
                next_row = row + delta_row
                if 0 <= next_col < cols and 0 <= next_row < rows:
                    neighbors.append(next_row * cols + next_col)
            table.append(tuple(neighbors))
    return tuple(table)


def _connection_cost_grid(grid, player):
    """在二维网格上执行 0-1 BFS，返回最低空位代价。"""
    rows, cols = _grid_size(grid)
    total = rows * cols
    opponent = BLUE if player == RED else RED
    flat = [grid[row][col] for row in range(rows) for col in range(cols)]
    distances = [INF] * total
    queue = deque()

    starts = range(cols) if player == RED else range(0, total, cols)
    for index in starts:
        value = flat[index]
        if value == opponent:
            continue
        weight = 0 if value == player else 1
        distances[index] = weight
        if weight == 0:
            queue.appendleft(index)
        else:
            queue.append(index)

    neighbors = _neighbor_table(rows, cols)
    while queue:
        index = queue.popleft()
        current = distances[index]
        row, col = divmod(index, cols)
        if ((player == RED and row == rows - 1)
                or (player == BLUE and col == cols - 1)):
            return current

        for next_index in neighbors[index]:
            value = flat[next_index]
            if value == opponent:
                continue
            weight = 0 if value == player else 1
            candidate = current + weight
            if candidate < distances[next_index]:
                distances[next_index] = candidate
                if weight == 0:
                    queue.appendleft(next_index)
                else:
                    queue.append(next_index)

    return INF


def connection_cost(board, player):
    """返回连接己方两侧边界所需的最低空位代价；已连通为 0。"""
    _require_color(player)
    return _connection_cost_grid(board.grid, player)


def _shortest_connection_grid(grid, player):
    rows, cols = _grid_size(grid)
    total = rows * cols
    opponent = BLUE if player == RED else RED
    flat = [grid[row][col] for row in range(rows) for col in range(cols)]
    distances = [INF] * total
    parent = {}
    queue = deque()

    starts = range(cols) if player == RED else range(0, total, cols)
    for index in starts:
        value = flat[index]
        if value == opponent:
            continue
        weight = 0 if value == player else 1
        distances[index] = weight
        if weight == 0:
            queue.appendleft(index)
        else:
            queue.append(index)

    neighbors = _neighbor_table(rows, cols)
    goal = None
    while queue:
        index = queue.popleft()
        row, col = divmod(index, cols)
        if ((player == RED and row == rows - 1)
                or (player == BLUE and col == cols - 1)):
            goal = index
            break

        current = distances[index]
        for next_index in neighbors[index]:
            value = flat[next_index]
            if value == opponent:
                continue
            weight = 0 if value == player else 1
            candidate = current + weight
            if candidate < distances[next_index]:
                distances[next_index] = candidate
                parent[next_index] = index
                if weight == 0:
                    queue.appendleft(next_index)
                else:
                    queue.append(next_index)

    if goal is None:
        return []

    path = []
    current = goal
    while current is not None:
        row, col = divmod(current, cols)
        path.append((col, row))
        current = parent.get(current)
    path.reverse()
    return path


def shortest_path_cells(board, player):
    """返回一条最低代价连接路径；不可达时返回空列表。"""
    _require_color(player)
    return _shortest_connection_grid(board.grid, player)


def _two_distance_from_side(flat, rows, cols, player, from_start=True):
    """计算每个格子到己方某侧边界的 Two-Distance（抗单步阻断距离）。

    思想：将同色连通块视作 0 代价超节点；从起始边界出发做 Dijkstra，
    当某个未确定节点（空位或己方连通块）收到第 2 个不同邻居的到达距离 d 时，
    空位确定为 d + 1，己方连通块确定为 d。
    """
    total = rows * cols
    opponent = BLUE if player == RED else RED
    neighbors = _neighbor_table(rows, cols)

    # 1. 将己方棋子合并为连通块超节点（编号 total .. total + num_groups - 1）
    group_of = [-1] * total
    group_cells = []
    for idx in range(total):
        if flat[idx] != player or group_of[idx] != -1:
            continue
        gid = len(group_cells)
        stack = [idx]
        group_of[idx] = gid
        members = []
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in neighbors[cur]:
                if flat[nb] == player and group_of[nb] == -1:
                    group_of[nb] = gid
                    stack.append(nb)
        group_cells.append(members)

    num_groups = len(group_cells)
    # 节点图：0..total-1 为空位节点，total..total+num_groups-1 为己方连通块超节点
    node_count = total + num_groups
    adj = [[] for _ in range(node_count)]
    for idx in range(total):
        if flat[idx] != EMPTY:
            continue
        seen_groups = set()
        for nb in neighbors[idx]:
            val = flat[nb]
            if val == EMPTY:
                adj[idx].append(nb)
            elif val == player:
                gnode = total + group_of[nb]
                if gnode not in seen_groups:
                    seen_groups.add(gnode)
                    adj[idx].append(gnode)
                    adj[gnode].append(idx)

    # 2. 边界初始化
    if player == RED:
        edge_cells = range(cols) if from_start else range(total - cols, total)
    else:
        edge_cells = (
            range(0, total, cols)
            if from_start else
            range(cols - 1, total, cols)
        )

    dist = [INF] * node_count
    hits = [0] * node_count
    settled = [False] * node_count
    heap = []

    for idx in edge_cells:
        val = flat[idx]
        if val == opponent:
            continue
        if val == player:
            gnode = total + group_of[idx]
            if dist[gnode] > 0:
                dist[gnode] = 0
                heapq.heappush(heap, (0, gnode))
        else:
            if dist[idx] > 1:
                dist[idx] = 1
                heapq.heappush(heap, (1, idx))

    # 3. Two-Distance Dijkstra：每个节点在收到第 2 个不同邻居松弛时入堆
    while heap:
        d, u = heapq.heappop(heap)
        if settled[u] or d > dist[u]:
            continue
        settled[u] = True
        for v in adj[u]:
            if settled[v]:
                continue
            hits[v] += 1
            if hits[v] == 2:
                cand = d + 1 if v < total else d
                if cand < dist[v]:
                    dist[v] = cand
                    heapq.heappush(heap, (cand, v))

    # 4. 还原到每个格子的距离数组
    cell_dist = [INF] * total
    for idx in range(total):
        val = flat[idx]
        if val == EMPTY:
            cell_dist[idx] = dist[idx]
        elif val == player:
            cell_dist[idx] = dist[total + group_of[idx]]
    return cell_dist


def two_distance_potentials(board, player):
    """返回 player 视角下每个空位的 Two-Distance 势能字典 {(q, r): d_start + d_end}。

    数值越小表示该空位对构建抗阻断虚连接越关键。
    """
    _require_color(player)
    rows, cols = _grid_size(board.grid)
    flat = [board.grid[r][c] for r in range(rows) for c in range(cols)]
    d_start = _two_distance_from_side(flat, rows, cols, player, from_start=True)
    d_end = _two_distance_from_side(flat, rows, cols, player, from_start=False)
    potentials = {}
    for idx, val in enumerate(flat):
        if val == EMPTY:
            total_d = d_start[idx] + d_end[idx]
            if total_d < INF:
                r, c = divmod(idx, cols)
                potentials[(c, r)] = total_d
    return potentials


def two_distance_cost(board, player):
    """返回 player 连通己方双边的 Two-Distance 综合代价（已连通为 0）。"""
    _require_color(player)
    rows, cols = _grid_size(board.grid)
    flat = [board.grid[r][c] for r in range(rows) for c in range(cols)]
    d_start = _two_distance_from_side(flat, rows, cols, player, from_start=True)
    d_end = _two_distance_from_side(flat, rows, cols, player, from_start=False)

    best = INF
    for idx, val in enumerate(flat):
        if val == player:
            s = d_start[idx] + d_end[idx]
            if s < best:
                best = s
        elif val == EMPTY:
            s = d_start[idx] + d_end[idx] - 1
            if s < best:
                best = s
    return 0 if best <= 0 else best


def evaluate_position(board, player):
    """结合最短距离（0-1 BFS）与抗阻断双距离（Two-Distance）输出归一化局面估值 [-1, 1]。"""
    _require_color(player)
    opponent = BLUE if player == RED else RED
    my_c1 = _connection_cost_grid(board.grid, player)
    opp_c1 = _connection_cost_grid(board.grid, opponent)
    if my_c1 == 0:
        return 1.0
    if opp_c1 == 0:
        return -1.0

    my_c2 = two_distance_cost(board, player)
    opp_c2 = two_distance_cost(board, opponent)
    cap = 32.0
    d1 = min(cap, opp_c1) - min(cap, my_c1)
    d2 = min(cap, opp_c2) - min(cap, my_c2)
    raw = 0.55 * d2 + 0.45 * d1
    import math
    return math.tanh(raw / 6.0)


def _candidate_is_empty(grid, q, r):
    rows, cols = _grid_size(grid)
    return 0 <= q < cols and 0 <= r < rows and grid[r][q] == EMPTY


def _score_move_with_baseline(board, q, r, player, own_before, opp_before):
    opponent = BLUE if player == RED else RED
    trial_grid = [row[:] for row in board.grid]
    trial_grid[r][q] = player

    own_after = _connection_cost_grid(trial_grid, player)
    opp_after = _connection_cost_grid(trial_grid, opponent)

    if own_before > 0 and own_after == 0:
        return WIN_SCORE

    own_gain = max(0.0, own_before - own_after)
    opp_delay = max(0.0, opp_after - opp_before)
    return OWN_WEIGHT * own_gain + BLOCK_WEIGHT * opp_delay


def score_move(board, q, r, player):
    """对单个候选点评分，返回己方连通收益和对手延迟收益的加权和。"""
    _require_color(player)
    if not _candidate_is_empty(board.grid, q, r):
        raise ValueError(f"候选位置非法或非空: {(q, r)!r}")

    opponent = BLUE if player == RED else RED
    own_before = _connection_cost_grid(board.grid, player)
    opp_before = _connection_cost_grid(board.grid, opponent)
    return _score_move_with_baseline(
        board, q, r, player, own_before=own_before, opp_before=opp_before
    )


def candidate_distance_score(board, move, player):
    """兼容旧接口：等价于 score_move(board, q, r, player)。"""
    if len(move) != 2:
        raise ValueError(f"候选坐标格式非法: {move!r}")
    return score_move(board, move[0], move[1], player)


def score_moves(board, player, moves=None):
    """批量评分；己方和对手的基准距离各只计算一次。"""
    _require_color(player)
    if moves is None:
        moves = board.legal_moves()
    moves = list(moves)
    opponent = BLUE if player == RED else RED
    own_before = _connection_cost_grid(board.grid, player)
    opp_before = _connection_cost_grid(board.grid, opponent)

    scores = {}
    for q, r in moves:
        if not _candidate_is_empty(board.grid, q, r):
            continue
        scores[(q, r)] = _score_move_with_baseline(
            board, q, r, player,
            own_before=own_before,
            opp_before=opp_before,
        )
    return scores


def heuristic_score_map(board, player, moves=None):
    """兼容旧接口：返回候选点到距离评分的映射。"""
    return score_moves(board, player, moves)
