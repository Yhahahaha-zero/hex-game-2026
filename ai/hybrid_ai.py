# -*- coding: utf-8 -*-
"""Two-Distance 评估 + 桥/3路边/死格战术 + MCTS-RAVE-Solver（渐进拓宽、子树复用与预思考）的 HybridAI。"""
import math
import random
import threading
import time

from ai.evaluation import (clone_board, connection_cost, evaluate_position,
                           score_moves, shortest_path_cells,
                           two_distance_potentials)
from ai.explanation import AIExplanation
from ai.native_mcts import (NativeMCTSEngine, NativeSearchConfig,
                            is_native_available)
from ai.tactics import (BRIDGE_PATTERNS, block_multiple_threats,
                        boundary_bridge_bonus, bridge_extension_cells,
                        bridge_mustplay_cells, bridge_score_map,
                        critical_cut_cells, dead_cells,
                        edge3_bridge_mustplay_cells,
                        edge_bridge_mustplay_cells, find_double_threat_moves,
                        find_vc_winning_move,
                        ladder_tactical_cells,
                        opponent_double_threat_replies, opponent_threats,
                        pairing_defense_cells,
                        shortest_path_key_weights)
from hex_ai import winning_moves
from hex_board import BLUE, COLS, DIRS, EMPTY, NEIGHBOR_TABLE, RED, ROWS


INF = 10_000.0
TOTAL = ROWS * COLS
RAVE_EXPLORE = 0.22
RAVE_EQUIV_BIAS = 0.0008
EXPAND_THRESHOLD = 4
ROOT_PRIOR_VISITS = 8.0
PW_BASE = 6
PW_COEFF = 2.2

# 蓝方针对红方中心开局 6F(5,5) 的经典强应对集合
_BLUE_RESPONSES_TO_CENTER = frozenset({
    (4, 6), (6, 4), (5, 4), (5, 6), (4, 5), (6, 5), (3, 7), (7, 3),
})

_NEURAL_PRIOR_LOCK = threading.Lock()
_NEURAL_PRIOR_CACHE = {"loaded": False, "model": None}


def _get_neural_prior_model():
    """进程级懒加载已验证的 HexNetV5，用于根节点策略先验；无 PyTorch 或权重异常时静默回退。"""
    if _NEURAL_PRIOR_CACHE["loaded"]:
        return _NEURAL_PRIOR_CACHE["model"]
    with _NEURAL_PRIOR_LOCK:
        if _NEURAL_PRIOR_CACHE["loaded"]:
            return _NEURAL_PRIOR_CACHE["model"]
        model = None
        try:
            import torch
            from ai.model_v5 import HexNetV5
            from ai.neural_ai import resolve_model_path

            model_path, _ = resolve_model_path()
            if model_path.is_file():
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                net = HexNetV5()
                net.load_state_dict(state_dict)
                net.eval()
                # 预热首帧 Conv2d 内核初始化，避免首步 choose_move() 出现冷启动抖动
                with torch.no_grad():
                    net(torch.zeros((1, 3, ROWS, COLS), dtype=torch.float32))
                model = net
        except Exception:
            model = None
        _NEURAL_PRIOR_CACHE["model"] = model
        _NEURAL_PRIOR_CACHE["loaded"] = True
        return model


def _predict_neural_root_policy(board, player):
    """在根节点执行单次 HexNetV5 推理（~1.5ms），返回 ``dict[(q, r), float]`` 合法落子概率。"""
    model = _get_neural_prior_model()
    if model is None:
        return {}
    try:
        import torch
        from ai.encode import encode_board
        from ai.model_v5 import get_legal_mask

        state = encode_board(board, player).unsqueeze(0)
        mask = get_legal_mask(board, "cpu")
        if not bool(mask.any()):
            return {}
        with torch.no_grad():
            logits, _ = model(state)
            masked = logits[0].masked_fill(~mask, -1e9)
            probs = torch.softmax(masked, dim=0).tolist()
        return {
            (idx % COLS, idx // COLS): probs[idx]
            for idx in range(TOTAL)
            if mask[idx]
        }
    except Exception:
        return {}


def _build_flat_tables():
    """预计算扁平索引邻接表、中心排序分与 O(1) 保桥查表（石桥 + 2路边桥 + 3路连边模板）。"""
    flat_neighbors = tuple(
        tuple(nr * COLS + nq for nq, nr in NEIGHBOR_TABLE[idx])
        for idx in range(TOTAL)
    )

    # 预计算每个格子的中心+短对角线静态优先级（供内部节点排序）
    static_order_score = tuple(
        -(abs(q - 5) + abs(r - 5)) - 0.65 * abs((q + r) - 10)
        for r in range(ROWS)
        for q in range(COLS)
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
    # 红方顶/底 2 路桥
    for q in range(COLS - 1):
        anchor = 1 * COLS + q
        p1, p2 = q, q + 1
        edge_saves[RED][p1].append((anchor, p2))
        edge_saves[RED][p2].append((anchor, p1))
    for q in range(1, COLS):
        anchor = (ROWS - 2) * COLS + q
        p1 = (ROWS - 1) * COLS + q
        p2 = (ROWS - 1) * COLS + (q - 1)
        edge_saves[RED][p1].append((anchor, p2))
        edge_saves[RED][p2].append((anchor, p1))
    # 蓝方左/右 2 路桥
    for r in range(ROWS - 1):
        anchor = r * COLS + 1
        p1, p2 = r * COLS, (r + 1) * COLS
        edge_saves[BLUE][p1].append((anchor, p2))
        edge_saves[BLUE][p2].append((anchor, p1))
    for r in range(1, ROWS):
        anchor = r * COLS + (COLS - 2)
        p1 = r * COLS + (COLS - 1)
        p2 = (r - 1) * COLS + (COLS - 1)
        edge_saves[BLUE][p1].append((anchor, p2))
        edge_saves[BLUE][p2].append((anchor, p1))

    # 3 路连边模板查表：(anchor, center_edge, reply_r1, wing_edge)
    # 对手落子入侵一翼时，只要 anchor 为己子且 center_edge/reply_r1/wing_edge 全空，立即下 reply_r1 保边
    edge3_saves = {
        RED: [[] for _ in range(TOTAL)],
        BLUE: [[] for _ in range(TOTAL)],
    }
    for q in range(COLS - 2):
        anc = 2 * COLS + q
        a, c0 = 1 * COLS + q, q
        c1 = q + 1
        b, c2 = 1 * COLS + (q + 1), q + 2
        edge3_saves[RED][a].append((anc, c1, b, c2))
        edge3_saves[RED][c0].append((anc, c1, b, c2))
        edge3_saves[RED][b].append((anc, c1, a, c0))
        edge3_saves[RED][c2].append((anc, c1, a, c0))
    for q in range(2, COLS):
        anc = (ROWS - 3) * COLS + q
        a, c0 = (ROWS - 2) * COLS + q, (ROWS - 1) * COLS + q
        c1 = (ROWS - 1) * COLS + (q - 1)
        b, c2 = (ROWS - 2) * COLS + (q - 1), (ROWS - 1) * COLS + (q - 2)
        edge3_saves[RED][a].append((anc, c1, b, c2))
        edge3_saves[RED][c0].append((anc, c1, b, c2))
        edge3_saves[RED][b].append((anc, c1, a, c0))
        edge3_saves[RED][c2].append((anc, c1, a, c0))
    for r in range(ROWS - 2):
        anc = r * COLS + 2
        a, c0 = r * COLS + 1, r * COLS
        c1 = (r + 1) * COLS
        b, c2 = (r + 1) * COLS + 1, (r + 2) * COLS
        edge3_saves[BLUE][a].append((anc, c1, b, c2))
        edge3_saves[BLUE][c0].append((anc, c1, b, c2))
        edge3_saves[BLUE][b].append((anc, c1, a, c0))
        edge3_saves[BLUE][c2].append((anc, c1, a, c0))
    for r in range(2, ROWS):
        anc = r * COLS + (COLS - 3)
        a, c0 = r * COLS + (COLS - 2), r * COLS + (COLS - 1)
        c1 = (r - 1) * COLS + (COLS - 1)
        b, c2 = (r - 1) * COLS + (COLS - 2), (r - 2) * COLS + (COLS - 1)
        edge3_saves[BLUE][a].append((anc, c1, b, c2))
        edge3_saves[BLUE][c0].append((anc, c1, b, c2))
        edge3_saves[BLUE][b].append((anc, c1, a, c0))
        edge3_saves[BLUE][c2].append((anc, c1, a, c0))

    return (
        flat_neighbors,
        static_order_score,
        tuple(tuple(items) for items in stone_saves),
        {c: tuple(tuple(items) for items in tbl) for c, tbl in edge_saves.items()},
        {c: tuple(tuple(items) for items in tbl) for c, tbl in edge3_saves.items()},
    )


(
    _FLAT_NEIGHBORS,
    _STATIC_ORDER_SCORE,
    _STONE_BRIDGE_SAVES,
    _EDGE_BRIDGE_SAVES,
    _EDGE3_BRIDGE_SAVES,
) = _build_flat_tables()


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


def _ranked_candidates(board, player, limit=26, dead=None, neural_probs=None):
    """融合 Two-Distance 势能、最短路径、桥接/3路/梯子战术、断路预警与可选神经先验生成候选排序。"""
    opponent = BLUE if player == RED else RED
    dead_set = dead_cells(board) if dead is None else dead
    neural_probs = neural_probs or {}
    move_count = len(board.history)

    my_pot = two_distance_potentials(board, player)
    opp_pot = two_distance_potentials(board, opponent)

    candidates = set(shortest_path_cells(board, player))
    candidates.update(shortest_path_cells(board, opponent))
    candidates.update(board.legal_moves(player))
    candidates.update(bridge_extension_cells(board, player))
    candidates.update(bridge_extension_cells(board, opponent))

    my_mustplay = (
        bridge_mustplay_cells(board, player)
        | edge_bridge_mustplay_cells(board, player)
    )
    opp_mustplay = (
        bridge_mustplay_cells(board, opponent)
        | edge_bridge_mustplay_cells(board, opponent)
    )
    my_edge3 = edge3_bridge_mustplay_cells(board, player)
    ladder_boost, ladder_penalty = ladder_tactical_cells(board, player)
    vc_def = pairing_defense_cells(board, player) if move_count >= 12 else set()
    candidates.update(my_mustplay)
    candidates.update(opp_mustplay)
    candidates.update(my_edge3)
    candidates.update(ladder_boost)
    candidates.update(vc_def)

    if neural_probs:
        top_neural = sorted(
            neural_probs.items(), key=lambda item: item[1], reverse=True
        )[:10]
        for cell, _ in top_neural:
            candidates.add(cell)

    # 早盘纳入蓝方经典中心反击集合
    is_blue_reply_center = (
        move_count == 1 and player == BLUE and board.grid[5][5] == RED
    )
    if is_blue_reply_center:
        candidates.update(_BLUE_RESPONSES_TO_CENTER)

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
    early_game = move_count < 10

    prelim = []
    for move in live_candidates:
        q, r = move
        s = 0.0
        if move in my_pot:
            s += max(0.0, (my_min_pot + 4 - my_pot[move])) * 2.1
        if move in opp_pot:
            s += max(0.0, (opp_min_pot + 4 - opp_pot[move])) * 1.9
        s += my_bridge_scores.get(move, 0.0) * 1.9
        s += opp_bridge_scores.get(move, 0.0) * 1.15
        if move in my_mustplay:
            s += 6.5
        if move in my_edge3:
            s += 4.2
        if move in opp_mustplay:
            s += 2.2
        if move in ladder_boost:
            s += 6.0
        elif move in ladder_penalty and move not in my_mustplay:
            s -= 5.5
        if move in vc_def:
            s += 3.5
        if move in my_ext:
            s += 1.5
        s += boundary_bridge_bonus(board, q, r, player) * 1.4
        s += key_weights.get(move, 0) * 1.6
        s += _local_score(board, q, r, player) * 0.7
        s += _center_score(q, r) * (0.95 if early_game else 0.30)
        if neural_probs:
            s += neural_probs.get(move, 0.0) * 14.0

        # 早盘修正：压低无邻子支撑的边角漂移点（避免开局第 2–4 手下 1K / 10C），奖励中腹短对角线
        if early_game:
            on_rim = q in (0, COLS - 1) or r in (0, ROWS - 1)
            if on_rim and move not in my_mustplay and move not in ladder_boost:
                s -= 6.0
            elif (q in (1, COLS - 2) or r in (1, ROWS - 2)) and move not in my_mustplay:
                s -= 2.0
            if 2 <= q <= 8 and 2 <= r <= 8 and abs((q + r) - 10) <= 2:
                s += 2.2
            if is_blue_reply_center and move in _BLUE_RESPONSES_TO_CENTER:
                s += 4.5

        prelim.append((s, move))

    prelim.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    top_for_dist = [move for _, move in prelim[:min(max(limit, 24), 28)]]
    distance_scores = score_moves(board, player, top_for_dist)
    cut_alerts = (
        critical_cut_cells(board, player, top_for_dist[:10], limit=8)
        if move_count >= 8 else {}
    )

    scored = []
    for base, move in prelim:
        total = base + distance_scores.get(move, 0.0) * 0.85
        if move in cut_alerts:
            total += cut_alerts[move] * 1.4
        scored.append((total, move))
    scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    return scored[:limit]


def _candidate_moves(board, player, limit=26):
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
    """在扁平数组上检测红方是否连通上下边界。"""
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


def _blue_won_flat(flat):
    """在扁平数组上检测蓝方是否连通左右边界。"""
    stack = []
    seen = bytearray(TOTAL)
    for idx in range(0, TOTAL, COLS):
        if flat[idx] == BLUE:
            stack.append(idx)
            seen[idx] = 1
    right_col = COLS - 1
    neighbors = _FLAT_NEIGHBORS
    while stack:
        cur = stack.pop()
        if cur % COLS == right_col:
            return True
        for nb in neighbors[cur]:
            if not seen[nb] and flat[nb] == BLUE:
                if nb % COLS == right_col:
                    return True
                seen[nb] = 1
                stack.append(nb)
    return False


def _color_won_flat(flat, color):
    return _red_won_flat(flat) if color == RED else _blue_won_flat(flat)


def _save_bridge_reply(flat, last_idx, current):
    """若对手刚落子入侵己方石桥、2 路边桥或 3 路连边模板，O(1) 返回保桥必应点，否则返回 -1。"""
    for a1, a2, partner in _STONE_BRIDGE_SAVES[last_idx]:
        if flat[partner] == EMPTY and flat[a1] == current and flat[a2] == current:
            return partner
    for anchor, partner in _EDGE_BRIDGE_SAVES[current][last_idx]:
        if flat[partner] == EMPTY and flat[anchor] == current:
            return partner
    for anchor, center_edge, reply_r1, wing_edge in _EDGE3_BRIDGE_SAVES[current][last_idx]:
        if (flat[anchor] == current
                and flat[center_edge] == EMPTY
                and flat[reply_r1] == EMPTY
                and flat[wing_edge] == EMPTY):
            return reply_r1
    return -1


def _fast_save_bridge_rollout(flat, empties, pos, n_empty, to_move, last_idx,
                              red_mask, blue_mask, rng):
    """基于石桥/2路/3路 Save-Bridge 策略与 Fisher-Yates O(1) 抽样的极速满盘模拟。"""
    current = to_move
    randrange = rng.randrange
    while n_empty > 0:
        idx = -1
        if last_idx >= 0:
            idx = _save_bridge_reply(flat, last_idx, current)
        if idx < 0:
            k = randrange(n_empty)
            idx = empties[k]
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
    """支持 Progressive Widening、MCTS-Solver 与子树复用的轻量化 RAVE 节点。"""

    __slots__ = (
        "to_move", "move_idx", "parent", "visits", "wins",
        "prior_visits", "prior_wins", "children", "untried",
        "amaf_visits", "amaf_wins", "expanded", "proven_winner",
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
        self.untried = None
        self.amaf_visits = {}
        self.amaf_wins = {}
        self.expanded = False
        self.proven_winner = 0


def _ordered_internal_untried(flat, empties, n_empty, to_move, last_idx):
    """为内部节点生成按局部战术优先级排序的未展开着法列表（栈尾为最高优先，供 pop() O(1) 取出）。"""
    reply = _save_bridge_reply(flat, last_idx, to_move) if last_idx >= 0 else -1
    hot_neighbors = set(_FLAT_NEIGHBORS[last_idx]) if last_idx >= 0 else ()
    scores = _STATIC_ORDER_SCORE
    # 升序排列，列表尾部优先级最高，pop() 即取出最佳未展开着法
    items = []
    for i in range(n_empty):
        idx = empties[i]
        s = scores[idx]
        if idx == reply:
            s += 100.0
        elif idx in hot_neighbors:
            s += 10.0
        items.append((s, idx))
    items.sort()
    return [idx for _, idx in items]


def _select_rave_child(node):
    """结合 MCTS-Solver 精确胜负与 UCT-RAVE 选择最优子节点。"""
    to_move = node.to_move
    opponent = BLUE if to_move == RED else RED

    # 1. 若已有数学证明必胜的子节点，立即选择
    for child in node.children.values():
        if child.proven_winner == to_move:
            return child

    log_parent = math.log(node.visits + 1.0)
    amaf_v = node.amaf_visits
    amaf_w = node.amaf_wins
    best_child = None
    best_score = -1e9
    fallback_child = None
    fallback_visits = -1

    for move_idx, child in node.children.items():
        if child.proven_winner == opponent:
            if child.visits > fallback_visits:
                fallback_visits = child.visits
                fallback_child = child
            continue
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
    return best_child if best_child is not None else fallback_child


def _widen_node(node):
    """按渐进拓宽（Progressive Widening）从 untried 取出下一个高优先着法实例化子节点。"""
    if not node.untried:
        return None
    next_idx = node.untried.pop()
    next_player = BLUE if node.to_move == RED else RED
    child = _RAVENode(next_player, move_idx=next_idx, parent=node)
    node.children[next_idx] = child
    return child


def _build_root_prior_arrays(ranked_candidates, danger_map=None, neural_probs=None,
                             child_values=None):
    """生成供 C 核心 MCTS 与 Python 核心共用的候选着法、胜率先验与归一化概率数组。"""
    danger_map = danger_map or {}
    neural_probs = neural_probs or {}
    child_values = child_values or {}
    cand_moves = []
    cand_priors = []
    cand_probs = []
    if not ranked_candidates:
        return cand_moves, cand_priors, cand_probs

    scores = [score for score, _ in ranked_candidates]
    s_min, s_max = min(scores), max(scores)
    span = max(1e-6, s_max - s_min)
    max_np = max((neural_probs.get(m, 0.0) for _, m in ranked_candidates), default=0.0)
    raw_weights = []
    for score, move in ranked_candidates:
        norm = (score - s_min) / span if s_max > s_min else 0.5
        if move in danger_map:
            prior_prob = 0.05
            weight = 0.01
        else:
            heur_p = 0.35 + 0.37 * norm
            if max_np > 1e-6:
                nn_norm = neural_probs.get(move, 0.0) / max_np
                prior_prob = 0.70 * heur_p + 0.30 * (0.35 + 0.42 * nn_norm)
                weight = 0.55 * (0.15 + norm) + 0.45 * (0.05 + nn_norm)
            else:
                prior_prob = heur_p
                weight = 0.15 + norm
            if move in child_values:
                v_win = max(0.12, min(0.88, float(child_values[move])))
                prior_prob = 0.55 * prior_prob + 0.45 * v_win
        cand_moves.append(move)
        cand_priors.append(prior_prob)
        raw_weights.append(weight)

    w_sum = sum(raw_weights) or 1.0
    cand_probs = [w / w_sum for w in raw_weights]
    return cand_moves, cand_priors, cand_probs


def _seed_root_node(root, root_flat, ranked_candidates, danger_map=None,
                    neural_probs=None):
    """在新建或复用的根节点上补充并校准启发式 + 神经网络混合先验。"""
    danger_map = danger_map or {}
    neural_probs = neural_probs or {}
    next_player = BLUE if root.to_move == RED else RED
    if ranked_candidates:
        scores = [score for score, _ in ranked_candidates]
        s_min, s_max = min(scores), max(scores)
        span = max(1e-6, s_max - s_min)
        max_np = max((neural_probs.get(m, 0.0) for _, m in ranked_candidates), default=0.0)
        for score, (q, r) in ranked_candidates:
            idx = r * COLS + q
            if root_flat[idx] != EMPTY:
                continue
            norm = (score - s_min) / span if s_max > s_min else 0.5
            if (q, r) in danger_map:
                prior_prob = 0.05
            else:
                heur_p = 0.35 + 0.37 * norm
                if max_np > 1e-6:
                    nn_norm = neural_probs.get((q, r), 0.0) / max_np
                    prior_prob = 0.72 * heur_p + 0.28 * (0.35 + 0.42 * nn_norm)
                else:
                    prior_prob = heur_p
            existing = root.children.get(idx)
            if existing is None:
                root.children[idx] = _RAVENode(
                    next_player,
                    move_idx=idx,
                    parent=root,
                    prior_visits=ROOT_PRIOR_VISITS,
                    prior_wins=ROOT_PRIOR_VISITS * prior_prob,
                )
            else:
                existing.parent = root
                existing.prior_visits = ROOT_PRIOR_VISITS
                existing.prior_wins = ROOT_PRIOR_VISITS * prior_prob
    # 若危险着法被剔除出安全搜索集，临时限制根节点只保留安全候选
    if danger_map and ranked_candidates:
        allowed = {r * COLS + q for _, (q, r) in ranked_candidates}
        for idx in list(root.children.keys()):
            if idx not in allowed:
                del root.children[idx]
    root.untried = []
    root.expanded = True


def _run_rave_simulations(root, root_flat, base_empties, base_pos,
                          root_red_count, root_blue_count, root_last_idx,
                          deadline, rng, cancel_event=None,
                          min_iterations=8, stop_on_root_proven=True):
    """在给定根节点上执行 MCTS-RAVE + Progressive Widening + MCTS-Solver 模拟循环。"""
    base_n_empty = len(base_empties)
    if base_n_empty == 0 or not root.children:
        return 0

    iterations = 0
    while iterations < min_iterations or time.perf_counter() < deadline:
        if cancel_event is not None and cancel_event.is_set():
            break
        if stop_on_root_proven and root.proven_winner == root.to_move:
            break

        flat = root_flat[:]
        empties = base_empties[:]
        pos = base_pos[:]
        n_empty = base_n_empty
        red_count = root_red_count
        blue_count = root_blue_count
        red_mask = 0
        blue_mask = 0
        last_idx = root_last_idx

        # 1. Selection & Progressive Widening
        node = root
        while node.proven_winner == 0 and n_empty > 0:
            if not node.expanded:
                if node.visits >= EXPAND_THRESHOLD:
                    node.untried = _ordered_internal_untried(
                        flat, empties, n_empty, node.to_move, last_idx
                    )
                    node.expanded = True
                else:
                    break

            # 非根节点按渐进拓宽逐步开放新分支
            if node.untried:
                max_children = PW_BASE + int(PW_COEFF * math.sqrt(node.visits + 1))
                if len(node.children) < max_children:
                    child = _widen_node(node)
                else:
                    child = _select_rave_child(node)
            elif node.children:
                child = _select_rave_child(node)
            else:
                break

            if child is None:
                break

            idx = child.move_idx
            n_empty -= 1
            p = pos[idx]
            tail = empties[n_empty]
            empties[p] = tail
            pos[tail] = p

            mover = node.to_move
            flat[idx] = mover
            if mover == RED:
                red_count += 1
                red_mask |= 1 << idx
            else:
                blue_count += 1
                blue_mask |= 1 << idx
            last_idx = idx
            node = child

            # 树内终局早停（仅在棋子数 >= 11 时检测，避免开局浪费）
            if node.proven_winner == 0:
                cnt = red_count if mover == RED else blue_count
                if cnt >= ROWS and _color_won_flat(flat, mover):
                    node.proven_winner = mover
                    break

            # 新创建的未访问节点直接进入模拟
            if node.visits == 0:
                break

        # 2. Simulation（若节点已数学证明胜负则直接跳出，免跑模拟）
        if node.proven_winner != 0:
            winner = node.proven_winner
        else:
            winner, red_mask, blue_mask = _fast_save_bridge_rollout(
                flat, empties, pos, n_empty, node.to_move, last_idx,
                red_mask, blue_mask, rng,
            )

        # 3. Backpropagation（MC + AMAF/RAVE + MCTS-Solver 胜负传播）
        cur = node
        while cur is not None:
            cur.visits += 1
            parent = cur.parent
            if parent is not None and winner == parent.to_move:
                cur.wins += 1.0

            # MCTS-Solver 向上传播精确胜负
            if cur.proven_winner == 0 and cur.expanded and cur.children:
                to_move = cur.to_move
                opp = BLUE if to_move == RED else RED
                any_win = False
                all_loss = not cur.untried
                for ch in cur.children.values():
                    if ch.proven_winner == to_move:
                        any_win = True
                        break
                    if ch.proven_winner != opp:
                        all_loss = False
                if any_win:
                    cur.proven_winner = to_move
                elif all_loss:
                    cur.proven_winner = opp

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

    return iterations


def _extract_best_from_root(root):
    """汇总根节点访问与胜率统计，优先返回 MCTS-Solver 证明必胜着法。"""
    stats = {}
    best_move = None
    best_key = None
    to_move = root.to_move
    opponent = BLUE if to_move == RED else RED

    for idx, child in root.children.items():
        move = (idx % COLS, idx // COLS)
        stats[move] = [child.visits, child.wins]
        win_rate = child.wins / child.visits if child.visits > 0 else 0.0
        amaf_v = root.amaf_visits.get(idx, 0)
        amaf_rate = root.amaf_wins[idx] / amaf_v if amaf_v > 0 else win_rate
        proven_rank = (
            2 if child.proven_winner == to_move
            else (0 if child.proven_winner == opponent else 1)
        )
        key = (proven_rank, child.visits, win_rate, amaf_rate, -move[0], -move[1])
        if best_key is None or key > best_key:
            best_key = key
            best_move = move
    return best_move, stats


def _board_state_tuple(board):
    flat = [board.grid[r][c] for r in range(ROWS) for c in range(COLS)]
    empties = [idx for idx, val in enumerate(flat) if val == EMPTY]
    pos = [-1] * TOTAL
    for i, idx in enumerate(empties):
        pos[idx] = i
    red_count = flat.count(RED)
    blue_count = flat.count(BLUE)
    last_idx = -1
    if board.history:
        lq, lr, _ = board.history[-1]
        last_idx = lr * COLS + lq
    return flat, empties, pos, red_count, blue_count, last_idx


class HybridAI:
    name = "HybridAI"
    time_limit_ms = 200

    def __init__(self, time_limit=0.20, seed=None, candidate_limit=52,
                 use_neural_prior=True, use_native=True, native_config=None,
                 use_vc_win=True, prior_backend="auto", prior_onnx_path=None,
                 use_value_lookahead=None, value_lookahead_top_k=8):
        self.time_limit = max(0.08, float(time_limit))
        self.time_limit_ms = int(self.time_limit * 1000)
        self.candidate_limit = max(20, int(candidate_limit))
        self.seed = seed
        self.use_neural_prior = bool(use_neural_prior)
        self.use_vc_win = bool(use_vc_win)
        self.prior_backend = str(prior_backend or "auto").strip().lower()
        self.prior_onnx_path = prior_onnx_path
        self.use_value_lookahead = (
            (self.time_limit >= 1.50) if use_value_lookahead is None
            else bool(use_value_lookahead)
        )
        self.value_lookahead_top_k = max(2, int(value_lookahead_top_k))
        self._active_prior_backend = None
        self._last_root_value = None
        self.native_config = native_config or NativeSearchConfig()
        self._native = None
        if use_native and is_native_available():
            try:
                self._native = NativeMCTSEngine(seed=seed)
            except Exception:
                self._native = None
        if self.use_neural_prior:
            if self.prior_backend in ("auto", "v6"):
                from ai.prior_v6 import get_v6_onnx_session
                if get_v6_onnx_session(self.prior_onnx_path) is not None:
                    self._active_prior_backend = "v6-onnx"
                else:
                    _get_neural_prior_model()
                    self._active_prior_backend = "v5-pt"
            else:
                _get_neural_prior_model()
                self._active_prior_backend = "v5-pt"
        self.rng = random.Random(seed)
        self._cancel_event = None
        self._move_now_event = None
        self.last_explanation = None
        self.last_ownership = None
        self.analysis_candidate_limit = 8

        # 子树复用与后台预思考缓存
        self._tree_lock = threading.Lock()
        self._cached_root = None
        self._cached_history = ()
        self._cached_player = None
        self.last_ponder_iterations = 0

    @property
    def using_native(self):
        return self._native is not None

    def close(self):
        if self._native is not None:
            self._native.close()
            self._native = None

    def set_seed(self, seed):
        self.seed = seed
        self.rng.seed(seed)
        if self._native is not None:
            self._native.set_seed(seed)

    def set_cancel_event(self, cancel_event):
        self._cancel_event = cancel_event

    def set_move_now_event(self, move_now_event):
        self._move_now_event = move_now_event

    def reset_tree(self):
        """清空缓存搜索树（新局、悔棋或换模式时调用）。"""
        with self._tree_lock:
            self._cached_root = None
            self._cached_history = ()
            self._cached_player = None
            self.last_ponder_iterations = 0
        if self._native is not None:
            self._native.reset_tree()

    def _try_reuse_subtree(self, board, player):
        """若当前棋盘是上次搜索/预思考根节点的同局面或 1~2 步后继，直接复用对应子树。"""
        with self._tree_lock:
            root = self._cached_root
            cached_hist = self._cached_history
            cached_player = self._cached_player
        if root is None:
            return None, 0

        cur_hist = tuple(board.history)
        delta = len(cur_hist) - len(cached_hist)
        if delta < 0 or delta > 2:
            return None, 0
        if cur_hist[:len(cached_hist)] != cached_hist:
            return None, 0

        node = root
        if delta == 0:
            if cached_player != player:
                return None, 0
        else:
            for q, r, color in cur_hist[len(cached_hist):]:
                if node.to_move != color:
                    return None, 0
                idx = r * COLS + q
                child = node.children.get(idx)
                if child is None:
                    return None, 0
                node = child
            if node.to_move != player:
                return None, 0

        node.parent = None
        return node, node.visits

    def _store_tree(self, board, player, root):
        with self._tree_lock:
            self._cached_root = root
            self._cached_history = tuple(board.history)
            self._cached_player = player

    def _get_root_prior_probs(self, board, player):
        self._last_root_value = None
        if not self.use_neural_prior:
            return {}
        if self.prior_backend in ("auto", "v6"):
            from ai.prior_v6 import predict_v6_root_policy_and_ownership
            probs, val, own = predict_v6_root_policy_and_ownership(
                board, player, onnx_path=self.prior_onnx_path
            )
            if probs:
                self._active_prior_backend = "v6-onnx"
                self._last_root_value = val
                if own is not None:
                    self.last_ownership = own
                return probs
        self._active_prior_backend = "v5-pt"
        return _predict_neural_root_policy(board, player)

    def _get_child_value_priors(self, board, player, search_ranked, remaining_sec):
        if (not self.use_neural_prior or not self.use_value_lookahead
                or self._active_prior_backend != "v6-onnx"
                or remaining_sec < 0.15):
            return {}
        from ai.prior_v6 import predict_v6_children_values
        top_moves = [mv for _, mv in search_ranked[:self.value_lookahead_top_k]]
        return predict_v6_children_values(
            board, player, top_moves, onnx_path=self.prior_onnx_path
        )

    def ponder(self, board, player_to_move, cancel_event, max_seconds=6.0):
        """在人类思考期间于后台线程预演 MCTS-RAVE 树，人类落子命中后可直接复用数千次先验模拟。"""
        if player_to_move not in (RED, BLUE) or not board.history:
            return 0
        if board.has_won(RED) or board.has_won(BLUE):
            return 0

        started = time.perf_counter()
        deadline = started + max(0.05, float(max_seconds))
        dead = dead_cells(board)
        neural_probs = self._get_root_prior_probs(board, player_to_move)
        ranked = _ranked_candidates(
            board, player_to_move, self.candidate_limit,
            dead=dead, neural_probs=neural_probs,
        )
        if not ranked:
            return 0

        if self._native is not None:
            cand_moves, cand_priors, cand_probs = _build_root_prior_arrays(
                ranked, neural_probs=neural_probs
            )
            _, _, meta = self._native.search(
                board,
                player_to_move,
                cand_moves,
                cand_priors,
                cand_probs=cand_probs,
                restrict_to_cands=False,
                time_limit_sec=max(0.05, float(max_seconds)),
                config=self.native_config,
                cancel_event=cancel_event,
                stop_on_root_proven=False,
                min_iterations=1,
            )
            self.last_ponder_iterations = int(meta.get("total_visits", 0))
            return int(meta.get("iterations", 0))

        root_flat, base_empties, base_pos, red_cnt, blue_cnt, last_idx = _board_state_tuple(board)
        reused, _ = self._try_reuse_subtree(board, player_to_move)
        root = reused if reused is not None else _RAVENode(player_to_move)
        _seed_root_node(root, root_flat, ranked, neural_probs=neural_probs)

        # 使用独立 RNG 避免与主线程/其他测试竞争
        ponder_rng = random.Random(self.rng.getrandbits(32))
        total_iters = 0
        while time.perf_counter() < deadline and not cancel_event.is_set():
            chunk_deadline = min(deadline, time.perf_counter() + 0.08)
            done = _run_rave_simulations(
                root, root_flat, base_empties, base_pos,
                red_cnt, blue_cnt, last_idx,
                chunk_deadline, ponder_rng,
                cancel_event=cancel_event,
                min_iterations=1,
                stop_on_root_proven=False,
            )
            total_iters += done
            self.last_ponder_iterations = root.visits
            if done == 0:
                break
        self._store_tree(board, player_to_move, root)
        return total_iters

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
            search_type="hybrid-mcts-rave-solver",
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
            self.reset_tree()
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
        neural_probs = self._get_root_prior_probs(board, player)
        ranked = _ranked_candidates(
            board, player, self.candidate_limit,
            dead=dead, neural_probs=neural_probs,
        )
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

        if self.use_vc_win and len(board.history) >= 10:
            vc_move = find_vc_winning_move(
                board, player, candidates=candidates[:16], max_checks=16
            )
            if vc_move is not None:
                tactic = "虚连接必胜"
                self._publish_explanation(
                    vc_move, tactic, started, ranked=ranked,
                    metadata={"proven_win": True, "engine": "vc-pairing"},
                )
                return vc_move, tactic

        safety_budget = (
            min(0.018, self.time_limit * 0.12)
            if self._native is not None else
            min(0.032, self.time_limit * 0.20)
        )
        ranked, danger_found, danger_map = _rerank_with_threat_safety(
            board,
            player,
            ranked,
            reply_limit=14,
            budget_seconds=safety_budget,
        )

        search_ranked = ranked
        if danger_found:
            safe_only = [item for item in ranked if item[1] not in danger_map]
            if safe_only:
                search_ranked = safe_only

        if len(search_ranked) == 1:
            move = search_ranked[0][1]
            reason = "双威胁规避" if danger_found else "唯一优选"
            self._publish_explanation(
                move, reason, started, ranked=search_ranked,
                metadata={"iterations": 0, "danger_found": danger_found},
            )
            return move, reason

        if self._native is not None:
            child_values = self._get_child_value_priors(
                board, player, search_ranked, deadline - time.perf_counter()
            )
            cand_moves, cand_priors, cand_probs = _build_root_prior_arrays(
                search_ranked, danger_map=danger_map, neural_probs=neural_probs,
                child_values=child_values,
            )
            class _AnyStop:
                def __init__(self, a, b):
                    self._a, self._b = a, b
                def is_set(self):
                    return bool((self._a is not None and self._a.is_set())
                                or (self._b is not None and self._b.is_set()))

            stop_ev = _AnyStop(self._cancel_event, self._move_now_event)
            remaining_sec = max(0.010, deadline - time.perf_counter())
            move, stats, meta = self._native.search(
                board,
                player,
                cand_moves,
                cand_priors,
                cand_probs=cand_probs,
                restrict_to_cands=bool(danger_found),
                time_limit_sec=remaining_sec,
                config=self.native_config,
                cancel_event=stop_ev,
                stop_on_root_proven=True,
                min_iterations=self.native_config.min_iterations,
            )
            if move is not None:
                total_sims = int(meta.get("total_visits", 0))
                new_iters = int(meta.get("iterations", 0))
                reused_visits = int(meta.get("reused_visits", 0))
                proven = int(meta.get("proven_winner", 0)) == player
                vc_flags = int(meta.get("vc_flags", 0))
                threads_used = int(meta.get("threads_used", 1))
                mustplay_size = int(meta.get("mustplay_size", 0))
                if vc_flags & 1:
                    reason = "H-Search 虚连接必胜"
                elif proven:
                    reason = f"RAVE 算杀必胜 {total_sims}次"
                else:
                    reason = f"Hybrid RAVE {total_sims}次"
                if vc_flags & 2:
                    reason += f" · Mustplay({mustplay_size})"
                if danger_found:
                    reason += " · 双威胁规避"
                self._publish_explanation(
                    move,
                    reason,
                    started,
                    ranked=search_ranked,
                    stats=stats,
                    metadata={
                        "iterations": new_iters,
                        "total_visits": total_sims,
                        "reused_visits": reused_visits,
                        "proven_win": proven,
                        "danger_found": danger_found,
                        "dead_pruned": max(len(dead), int(meta.get("dead_count", 0))),
                        "neural_prior_used": bool(neural_probs),
                        "prior_backend": self._active_prior_backend if neural_probs else None,
                        "neural_root_value": (
                            round(float(self._last_root_value), 4)
                            if self._last_root_value is not None else None
                        ),
                        "root_win_rate": (
                            round(stats[move][1] / stats[move][0], 4)
                            if (move in stats and stats[move][0] > 0) else None
                        ),
                        "value_lookahead_count": len(child_values),
                        "threads_used": threads_used,
                        "vc_flags": vc_flags,
                        "mustplay_size": mustplay_size,
                        "native_abi": 2,
                        "engine": "native-c11",
                    },
                )
                return move, reason

        root_flat, base_empties, base_pos, red_cnt, blue_cnt, last_idx = _board_state_tuple(board)
        reused_root, reused_visits = self._try_reuse_subtree(board, player)
        root = reused_root if reused_root is not None else _RAVENode(player)
        _seed_root_node(
            root, root_flat, search_ranked,
            danger_map=danger_map, neural_probs=neural_probs,
        )

        remaining_deadline = max(time.perf_counter() + 0.01, deadline)
        new_iters = _run_rave_simulations(
            root, root_flat, base_empties, base_pos,
            red_cnt, blue_cnt, last_idx,
            remaining_deadline, self.rng,
            cancel_event=self._cancel_event,
            min_iterations=8,
            stop_on_root_proven=True,
        )
        self._store_tree(board, player, root)

        move, stats = _extract_best_from_root(root)
        if move is not None:
            total_sims = root.visits
            proven = root.proven_winner == player
            if proven:
                reason = f"RAVE 算杀必胜 {total_sims}次"
            else:
                reason = f"Hybrid RAVE {total_sims}次"
            if danger_found:
                reason += " · 双威胁规避"
            self._publish_explanation(
                move,
                reason,
                started,
                ranked=search_ranked,
                stats=stats,
                metadata={
                    "iterations": new_iters,
                    "total_visits": total_sims,
                    "reused_visits": reused_visits,
                    "proven_win": proven,
                    "danger_found": danger_found,
                    "dead_pruned": len(dead),
                    "neural_prior_used": bool(neural_probs),
                },
            )
            return move, reason

        move = search_ranked[0][1]
        reason = "双威胁规避" if danger_found else "路径评估"
        self._publish_explanation(move, reason, started, ranked=search_ranked)
        return move, reason
