# -*- coding: utf-8 -*-
"""Two-Distance 势能评估 + 桥/死格战术 + 多层 MCTS-RAVE（Save-Bridge Rollout）的 HybridAI。"""
import math
import random
import time

from ai.evaluation import (clone_board, connection_cost, evaluate_position,
                           score_moves, shortest_path_cells,
                           two_distance_potentials)
from ai.explanation import AIExplanation
from ai.tactics import (BRIDGE_PATTERNS, block_multiple_threats,
                        boundary_bridge_bonus, bridge_extension_cells,
                        bridge_mustplay_cells, bridge_score_map, dead_cells,
                        edge_bridge_mustplay_cells, find_double_threat_moves,
                        opponent_double_threat_replies, opponent_threats,
                        shortest_path_key_weights)
from hex_ai import winning_moves
from hex_board import BLUE, COLS, DIRS, EMPTY, NEIGHBOR_TABLE, RED, ROWS


INF = 10_000.0
TOTAL = ROWS * COLS
RAVE_EXPLORE = 0.25
RAVE_EQUIV_BIAS = 0.001
EXPAND_THRESHOLD = 4
ROOT_PRIOR_VISITS = 8.0


def _build_flat_tables():
    """预计算扁平索引邻接表与 O(1) 保桥查表（石桥 + 边路 2 路桥）。"""
    flat_neighbors = tuple(
        tuple(nr * COLS + nq for nq, nr in NEIGHBOR_TABLE[idx])
        for idx in range(TOTAL)
    )

    stone_saves = [[] for _ in range(TOTAL)]
    seen_pairs = set()
    for r in range(ROWS):
        for q in range(COLS):
            a1 = r * COLS + q
            for (dq, dr), (c1q, c1r), (c2q, c2r) in BRIDGE_PATTERNS:
                tq, tr = q + dq, r + dr
                if not (0 <= tq < COLS and 0 <= tr < ROWS):
                    continue
                a2 = tr * COLS + tq
                pair = (a1, a2) if a1 < a2 else (a2, a1)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                p1 = (r + c1r) * COLS + (q + c1q)
                p2 = (r + c2r) * COLS + (q + c2q)
                stone_saves[p1].append((a1, a2, p2))
                stone_saves[p2].append((a1, a2, p1))

    edge_saves = {
        RED: [[] for _ in range(TOTAL)],
        BLUE: [[] for _ in range(TOTAL)],
    }
    # 红方顶边 2 路 (q, 1) -> (q, 0) / (q + 1, 0)
    for q in range(COLS - 1):
        anchor = 1 * COLS + q
        p1 = q
        p2 = q + 1
        edge_saves[RED][p1].append((anchor, p2))
        edge_saves[RED][p2].append((anchor, p1))
    # 红方底边 2 路 (q, 9) -> (q, 10) / (q - 1, 10)
    for q in range(1, COLS):
        anchor = (ROWS - 2) * COLS + q
        p1 = (ROWS - 1) * COLS + q
        p2 = (ROWS - 1) * COLS + (q - 1)
        edge_saves[RED][p1].append((anchor, p2))
        edge_saves[RED][p2].append((anchor, p1))
    # 蓝方左边 2 路 (1, r) -> (0, r) / (0, r + 1)
    for r in range(ROWS - 1):
        anchor = r * COLS + 1
        p1 = r * COLS
        p2 = (r + 1) * COLS
        edge_saves[BLUE][p1].append((anchor, p2))
        edge_saves[BLUE][p2].append((anchor, p1))
    # 蓝方右边 2 路 (9, r) -> (10, r) / (10, r - 1)
    for r in range(1, ROWS):
        anchor = r * COLS + (COLS - 2)
        p1 = r * COLS + (COLS - 1)
        p2 = (r - 1) * COLS + (COLS - 1)
        edge_saves[BLUE][p1].append((anchor, p2))
        edge_saves[BLUE][p2].append((anchor, p1))

    return (
        flat_neighbors,
        tuple(tuple(items) for items in stone_saves),
        {
            color: tuple(tuple(items) for items in table)
            for color, table in edge_saves.items()
        },
    )


_FLAT_NEIGHBORS, _STONE_BRIDGE_SAVES, _EDGE_BRIDGE_SAVES = _build_flat_tables()


def _neighbors(q, r):
    return NEIGHBOR_TABLE[r * COLS + q]


def _local_score(board, q, r, player):
    opponent = BLUE if player == RED else RED
    own = enemy = 0
    grid = board.grid
    for nq, nr in NEIGHBOR_TABLE[r * COLS + q]:
        value = grid[nr][nq]
        if value == player:
            own += 1
        elif value == opponent:
            enemy += 1
    score = own * 2.0 - enemy * 0.5
    if player == RED:
        score += 0.8 if r in (0, ROWS - 1) else 0.0
    else:
        score += 0.8 if q in (0, COLS - 1) else 0.0
    return score


def _center_score(q, r):
    return 6.0 - (abs(q - 5) + abs(r - 5)) * 0.55


def evaluate(board, player):
    """兼容旧接口的局面评估：结合 0-1 BFS 与 Two-Distance 抗阻断估值。"""
    my_distance = connection_cost(board, player)
    opponent = BLUE if player == RED else RED
    opponent_distance = connection_cost(board, opponent)
    if my_distance == 0:
        return 100000.0
    if opponent_distance == 0:
        return -100000.0
    norm = evaluate_position(board, player)
    return (opponent_distance - my_distance) * 10.0 + norm * 30.0


def _ranked_candidates(board, player, limit=32, dead=None):
    """融合 Two-Distance 势能、最短路径、桥型/跳桥延伸与局部形态生成候选排序。"""
    opponent = BLUE if player == RED else RED
    dead_set = dead_cells(board) if dead is None else dead

    my_pot = two_distance_potentials(board, player)
    opp_pot = two_distance_potentials(board, opponent)

    candidates = set(shortest_path_cells(board, player))
    candidates.update(shortest_path_cells(board, opponent))
    candidates.update(board.legal_moves(player))
    candidates.update(bridge_extension_cells(board, player))
    candidates.update(bridge_extension_cells(board, opponent))

    my_mustplay = bridge_mustplay_cells(board, player) | edge_bridge_mustplay_cells(board, player)
    opp_mustplay = bridge_mustplay_cells(board, opponent) | edge_bridge_mustplay_cells(board, opponent)
    candidates.update(my_mustplay)
    candidates.update(opp_mustplay)

    # 纳入双方 Two-Distance 最关键的空位热点
    if my_pot:
        my_min = min(my_pot.values())
        for cell, val in my_pot.items():
            if val <= my_min + 2:
                candidates.add(cell)
    if opp_pot:
        opp_min = min(opp_pot.values())
        for cell, val in opp_pot.items():
            if val <= opp_min + 2:
                candidates.add(cell)

    live_candidates = [
        move for move in candidates
        if board.is_empty(*move) and move not in dead_set
    ]
    if not live_candidates:
        live_candidates = [
            move for move in board.legal_moves()
            if move not in dead_set
        ] or board.legal_moves()

    my_bridge_scores = bridge_score_map(board, player)
    opp_bridge_scores = bridge_score_map(board, opponent)
    key_weights = shortest_path_key_weights(board, player)
    my_ext = bridge_extension_cells(board, player)

    my_min_pot = min(my_pot.values()) if my_pot else 22
    opp_min_pot = min(opp_pot.values()) if opp_pot else 22

    # 先用快速特征粗排，再对前 24 个候选做精确 0-1 BFS 距离差评分
    prelim = []
    for move in live_candidates:
        q, r = move
        s = 0.0
        if move in my_pot:
            s += max(0.0, (my_min_pot + 4 - my_pot[move])) * 2.2
        if move in opp_pot:
            s += max(0.0, (opp_min_pot + 4 - opp_pot[move])) * 1.9
        s += my_bridge_scores.get(move, 0.0) * 1.8
        s += opp_bridge_scores.get(move, 0.0) * 1.1
        if move in my_mustplay:
            s += 5.5
        if move in opp_mustplay:
            s += 2.2
        if move in my_ext:
            s += 1.4
        s += boundary_bridge_bonus(board, q, r, player) * 1.5
        s += key_weights.get(move, 0) * 1.6
        s += _local_score(board, q, r, player) * 0.7
        s += _center_score(q, r) * 0.3
        prelim.append((s, move))

    prelim.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    top_for_dist = [move for _, move in prelim[:max(limit, 24)]]
    distance_scores = score_moves(board, player, top_for_dist)

    scored = []
    for base, move in prelim:
        total = base + distance_scores.get(move, 0.0) * 0.85
        scored.append((total, move))
    scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    return scored[:limit]


def _candidate_moves(board, player, limit=32):
    return [move for _, move in _ranked_candidates(board, player, limit)]


def _rerank_with_threat_safety(board, player, ranked, reply_limit=14,
                               budget_seconds=0.03):
    """有限两层威胁复检：识别并重罚会放任对手形成双威胁的候选着法。"""
    started = time.perf_counter()
    adjusted = []
    danger_map = {}
    danger_found = False
    for index, (base_score, move) in enumerate(ranked):
        if index >= 16 or time.perf_counter() - started >= budget_seconds:
            adjusted.extend(ranked[index:])
            break

        trial = clone_board(board)
        trial.place(move[0], move[1], player)
        dangerous = opponent_double_threat_replies(
            trial, player, limit=reply_limit
        )
        if dangerous:
            danger_found = True
            danger_map[move] = len(dangerous)
        adjusted.append((base_score - 60.0 * len(dangerous), move))

    adjusted.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    return adjusted, danger_found, danger_map


def _red_won_flat(flat):
    """在满盘 11×11 扁平数组上执行单次红方连通检测（Hex 无和棋：红未连通则蓝必胜）。"""
    stack = []
    seen = bytearray(TOTAL)
    for idx in range(COLS):
        if flat[idx] == RED:
            stack.append(idx)
            seen[idx] = 1
    bottom_start = (ROWS - 1) * COLS
    neighbors = _FLAT_NEIGHBORS
    while stack:
        cur = stack.pop()
        if cur >= bottom_start:
            return True
        for nb in neighbors[cur]:
            if not seen[nb] and flat[nb] == RED:
                if nb >= bottom_start:
                    return True
                seen[nb] = 1
                stack.append(nb)
    return False


def _save_bridge_reply(flat, last_idx, current):
    """若对手刚落子入侵己方石桥或边路 2 路桥，O(1) 返回保桥必应点，否则返回 -1。"""
    for a1, a2, partner in _STONE_BRIDGE_SAVES[last_idx]:
        if flat[partner] == EMPTY and flat[a1] == current and flat[a2] == current:
            return partner
    for anchor, partner in _EDGE_BRIDGE_SAVES[current][last_idx]:
        if flat[partner] == EMPTY and flat[anchor] == current:
            return partner
    return -1


def _fast_save_bridge_rollout(flat, empties, pos, n_empty, to_move, last_idx,
                              red_mask, blue_mask, rng):
    """基于 Save-Bridge 策略与 Fisher-Yates O(1) 抽样的极速满盘模拟。"""
    current = to_move
    randrange = rng.randrange
    while n_empty > 0:
        idx = -1
        if last_idx >= 0:
            idx = _save_bridge_reply(flat, last_idx, current)
        if idx < 0:
            k = randrange(n_empty)
            idx = empties[k]
        # O(1) swap-remove from empties
        n_empty -= 1
        p = pos[idx]
        tail = empties[n_empty]
        empties[p] = tail
        pos[tail] = p

        flat[idx] = current
        if current == RED:
            red_mask |= 1 << idx
            current = BLUE
        else:
            blue_mask |= 1 << idx
            current = RED
        last_idx = idx

    winner = RED if _red_won_flat(flat) else BLUE
    return winner, red_mask, blue_mask


class _RAVENode:
    """轻量化 MCTS-RAVE 节点（不持有棋盘副本，内存占用极低）。"""

    __slots__ = (
        "to_move", "move_idx", "parent", "visits", "wins",
        "prior_visits", "prior_wins", "children",
        "amaf_visits", "amaf_wins", "expanded",
    )

    def __init__(self, to_move, move_idx=-1, parent=None,
                 prior_visits=0.0, prior_wins=0.0):
        self.to_move = to_move
        self.move_idx = move_idx
        self.parent = parent
        self.visits = 0
        self.wins = 0.0
        self.prior_visits = prior_visits
        self.prior_wins = prior_wins
        self.children = {}
        self.amaf_visits = {}
        self.amaf_wins = {}
        self.expanded = False


def _select_rave_child(node):
    """按 UCT + MC-RAVE 混合公式选择子节点。"""
    log_parent = math.log(node.visits + 1.0)
    amaf_v = node.amaf_visits
    amaf_w = node.amaf_wins
    best_child = None
    best_score = -1e9
    for move_idx, child in node.children.items():
        v = child.visits + child.prior_visits
        q_mc = (child.wins + child.prior_wins) / v if v > 0.0 else 0.5
        av = amaf_v.get(move_idx, 0)
        if av > 0:
            q_rave = amaf_w[move_idx] / av
            beta = av / (v + av + RAVE_EQUIV_BIAS * v * av)
            q = (1.0 - beta) * q_mc + beta * q_rave
        else:
            q = q_mc
        explore = RAVE_EXPLORE * math.sqrt(log_parent / (child.visits + 1.0))
        score = q + explore
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def _expand_internal_node(node, empties, n_empty):
    """展开非根节点，创建剩余空位的轻量 RAVE 子节点。"""
    next_player = BLUE if node.to_move == RED else RED
    children = node.children
    for i in range(n_empty):
        idx = empties[i]
        children[idx] = _RAVENode(next_player, move_idx=idx, parent=node)
    node.expanded = True


def _mcts_rave(board, player, ranked_candidates, deadline, rng,
               danger_map=None, cancel_event=None):
    """多层 MCTS-RAVE 树搜索 + Save-Bridge 快速模拟。"""
    if not ranked_candidates:
        return None, 0, {}

    danger_map = danger_map or {}
    root_flat = [board.grid[r][c] for r in range(ROWS) for c in range(COLS)]
    base_empties = [idx for idx, val in enumerate(root_flat) if val == EMPTY]
    base_n_empty = len(base_empties)
    if base_n_empty == 0:
        return None, 0, {}

    base_pos = [-1] * TOTAL
    for i, idx in enumerate(base_empties):
        base_pos[idx] = i

    # 将启发式分数归一化到先验胜率 [0.35, 0.72]，危险着法强力压低
    scores = [score for score, _ in ranked_candidates]
    s_min, s_max = min(scores), max(scores)
    span = max(1e-6, s_max - s_min)

    root = _RAVENode(player)
    next_player = BLUE if player == RED else RED
    candidate_indices = []
    for score, (q, r) in ranked_candidates:
        idx = r * COLS + q
        if root_flat[idx] != EMPTY:
            continue
        candidate_indices.append(idx)
        norm = (score - s_min) / span if s_max > s_min else 0.5
        prior_prob = 0.35 + 0.37 * norm
        if (q, r) in danger_map:
            prior_prob = 0.05
        root.children[idx] = _RAVENode(
            next_player,
            move_idx=idx,
            parent=root,
            prior_visits=ROOT_PRIOR_VISITS,
            prior_wins=ROOT_PRIOR_VISITS * prior_prob,
        )
    root.expanded = True

    if not candidate_indices:
        return None, 0, {}
    if len(candidate_indices) == 1:
        only = candidate_indices[0]
        move = (only % COLS, only // COLS)
        return move, 1, {move: [1, 1.0]}

    root_last_idx = -1
    if board.history:
        lq, lr, _ = board.history[-1]
        root_last_idx = lr * COLS + lq

    iterations = 0
    while iterations < 8 or time.perf_counter() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            break

        flat = root_flat[:]
        empties = base_empties[:]
        pos = base_pos[:]
        n_empty = base_n_empty
        red_mask = 0
        blue_mask = 0
        last_idx = root_last_idx

        # 1. Selection（树下降）
        node = root
        while node.expanded and node.children and n_empty > 0:
            child = _select_rave_child(node)
            idx = child.move_idx
            n_empty -= 1
            p = pos[idx]
            tail = empties[n_empty]
            empties[p] = tail
            pos[tail] = p

            mover = node.to_move
            flat[idx] = mover
            if mover == RED:
                red_mask |= 1 << idx
            else:
                blue_mask |= 1 << idx
            last_idx = idx
            node = child

        # 2. Expansion（达到访问阈值后惰性展开内部节点）
        if not node.expanded and n_empty > 0 and node.visits >= EXPAND_THRESHOLD:
            _expand_internal_node(node, empties, n_empty)
            if node.children:
                child = _select_rave_child(node)
                idx = child.move_idx
                n_empty -= 1
                p = pos[idx]
                tail = empties[n_empty]
                empties[p] = tail
                pos[tail] = p

                mover = node.to_move
                flat[idx] = mover
                if mover == RED:
                    red_mask |= 1 << idx
                else:
                    blue_mask |= 1 << idx
                last_idx = idx
                node = child

        # 3. Simulation（Save-Bridge 极速满盘模拟）
        winner, red_mask, blue_mask = _fast_save_bridge_rollout(
            flat, empties, pos, n_empty, node.to_move, last_idx,
            red_mask, blue_mask, rng,
        )

        # 4. Backpropagation（同时更新 MC 与 AMAF/RAVE 统计）
        cur = node
        while cur is not None:
            cur.visits += 1
            parent = cur.parent
            if parent is not None and winner == parent.to_move:
                cur.wins += 1.0
            if cur.expanded and cur.children:
                mask = red_mask if cur.to_move == RED else blue_mask
                won = 1.0 if winner == cur.to_move else 0.0
                amaf_v = cur.amaf_visits
                amaf_w = cur.amaf_wins
                for m_idx in cur.children:
                    if (mask >> m_idx) & 1:
                        amaf_v[m_idx] = amaf_v.get(m_idx, 0) + 1
                        amaf_w[m_idx] = amaf_w.get(m_idx, 0.0) + won
            cur = parent

        iterations += 1

    # 汇总根节点统计（选访问量最高的稳健着法，并结合胜率破平）
    stats = {}
    best_move = None
    best_key = None
    for idx, child in root.children.items():
        move = (idx % COLS, idx // COLS)
        stats[move] = [child.visits, child.wins]
        win_rate = child.wins / child.visits if child.visits > 0 else 0.0
        amaf_v = root.amaf_visits.get(idx, 0)
        amaf_rate = root.amaf_wins[idx] / amaf_v if amaf_v > 0 else win_rate
        key = (child.visits, win_rate, amaf_rate, -move[0], -move[1])
        if best_key is None or key > best_key:
            best_key = key
            best_move = move

    return best_move, iterations, stats


class HybridAI:
    name = "HybridAI"
    time_limit_ms = 200

    def __init__(self, time_limit=0.20, seed=None, candidate_limit=32):
        self.time_limit = max(0.08, float(time_limit))
        self.time_limit_ms = int(self.time_limit * 1000)
        self.candidate_limit = max(20, int(candidate_limit))
        self.rng = random.Random(seed)
        self._cancel_event = None
        self.last_explanation = None
        self.analysis_candidate_limit = 8

    def set_seed(self, seed):
        self.rng.seed(seed)

    def set_cancel_event(self, cancel_event):
        self._cancel_event = cancel_event

    def _publish_explanation(self, move, tactic, started, ranked=None,
                             stats=None, metadata=None):
        candidate_rows = []
        if stats:
            ordered = sorted(
                stats.items(),
                key=lambda item: (item[1][0], item[1][1], item[0]),
                reverse=True,
            )
            moves = [item[0] for item in ordered]
            if move in moves:
                moves.remove(move)
                moves.insert(0, move)
            for cell in moves[:8]:
                visits, wins = stats[cell]
                candidate_rows.append({
                    "move": cell,
                    "visits": visits,
                    "score": round(wins / visits, 4) if visits else 0.0,
                    "reason": tactic,
                })
            score_type = "蒙特卡洛胜率"
        elif ranked:
            ordered_ranked = list(ranked)
            for index, (_, cell) in enumerate(ordered_ranked):
                if cell == move:
                    ordered_ranked.insert(0, ordered_ranked.pop(index))
                    break
            for score, cell in ordered_ranked[:8]:
                candidate_rows.append({
                    "move": cell,
                    "score": round(float(score), 4),
                    "reason": tactic,
                })
            score_type = "启发式综合分"
        else:
            candidate_rows.append({"move": move, "score": None, "reason": tactic})
            score_type = "无评分"
        self.last_explanation = AIExplanation(
            selected_move=move,
            tactic=tactic,
            candidates=tuple(candidate_rows),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 3),
            search_type="hybrid-mcts-rave",
            score_type=score_type,
            metadata=dict(metadata or {}),
        )

    def analysis_candidates(self, limit=None):
        """Return a read-only candidate snapshot for optional LLM ranking."""
        explanation = self.last_explanation
        if explanation is None:
            return ()
        requested = self.analysis_candidate_limit if limit is None else int(limit)
        requested = max(1, min(8, requested))
        rows = []
        for rank, item in enumerate(explanation.candidates[:requested], 1):
            move = item.get("move")
            if not isinstance(move, tuple) or len(move) != 2:
                try:
                    move = tuple(move)
                except TypeError:
                    continue
            rows.append({
                "move": move,
                "base_rank": rank,
                "base_score": item.get("score"),
                "base_score_type": explanation.score_type,
                "reason": item.get("reason", explanation.tactic),
                "visits": item.get("visits"),
            })
        return tuple(rows)

    def choose_move(self, board, player):
        started = time.perf_counter()
        deadline = started + self.time_limit
        legal = board.legal_moves()
        if not legal:
            raise ValueError("没有合法落子")
        if not board.history and board.is_empty(5, 5):
            move = (5, 5)
            tactic = "中心开局"
            self._publish_explanation(move, tactic, started)
            return move, tactic

        wins = winning_moves(board, player)
        if wins:
            move = sorted(wins)[0]
            tactic = "直接获胜"
            self._publish_explanation(
                move, tactic, started,
                ranked=[(0.0, cell) for cell in wins],
            )
            return move, tactic

        threats = opponent_threats(board, player)
        if len(threats) == 1:
            move = threats[0]
            tactic = "紧急防守"
            self._publish_explanation(move, tactic, started)
            return move, tactic
        if len(threats) >= 2:
            move = block_multiple_threats(board, player)
            if move is not None:
                tactic = "多威胁最佳防守"
                self._publish_explanation(move, tactic, started)
                return move, tactic

        dead = dead_cells(board)
        ranked = _ranked_candidates(board, player, self.candidate_limit, dead=dead)
        candidates = [move for _, move in ranked]
        if not candidates:
            move = sorted(legal)[0]
            tactic = "兜底落子"
            self._publish_explanation(move, tactic, started)
            return move, tactic

        double_moves = set(find_double_threat_moves(board, player, candidates[:24]))
        for move in candidates[:24]:
            if move in double_moves:
                tactic = "创造双威胁"
                self._publish_explanation(move, tactic, started, ranked=ranked)
                return move, tactic

        safety_budget = min(0.035, self.time_limit * 0.22)
        ranked, danger_found, danger_map = _rerank_with_threat_safety(
            board,
            player,
            ranked,
            reply_limit=14,
            budget_seconds=safety_budget,
        )

        # 若发现会放任对手双威胁的着法，在存在安全着法时仅在安全集上搜索
        search_ranked = ranked
        if danger_found:
            safe_only = [item for item in ranked if item[1] not in danger_map]
            if safe_only:
                search_ranked = safe_only

        # 确保 MCTS 至少拥有少量预算且严守单步 deadline
        remaining_deadline = max(time.perf_counter() + 0.01, deadline)
        move, iterations, stats = _mcts_rave(
            board,
            player,
            search_ranked,
            remaining_deadline,
            self.rng,
            danger_map=danger_map,
            cancel_event=self._cancel_event,
        )
        if move is not None:
            reason = f"Hybrid RAVE {iterations}次"
            if danger_found:
                reason += " · 双威胁规避"
            self._publish_explanation(
                move,
                reason,
                started,
                ranked=search_ranked,
                stats=stats,
                metadata={
                    "iterations": iterations,
                    "danger_found": danger_found,
                    "dead_pruned": len(dead),
                },
            )
            return move, reason

        move = search_ranked[0][1]
        reason = "双威胁规避" if danger_found else "路径评估"
        self._publish_explanation(move, reason, started, ranked=search_ranked)
        return move, reason
