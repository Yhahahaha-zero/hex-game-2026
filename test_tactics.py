# -*- coding: utf-8 -*-
"""桥型、双威胁、多威胁防守和关键路径测试。"""
import unittest

from ai.tactics import (BRIDGE_WEIGHT, DOUBLE_BRIDGE_WEIGHT,
                        MUSTPLAY_WEIGHT, block_multiple_threats,
                        boundary_bridge_bonus, bridge_extension_cells,
                        bridge_mustplay_cells, bridge_score_map,
                        creates_double_threat, critical_cut_cells, dead_cells,
                        double_bridge_cells, edge3_bridge_mustplay_cells,
                        edge_bridge_mustplay_cells,
                        find_bridge_states, find_bridges,
                        find_double_threat_moves, find_pairing_win_path,
                        find_vc_winning_move, has_pairing_win, hex_distance,
                        is_dead_cell, key_path_cells, ladder_tactical_cells,
                        opponent_double_threat_replies, opponent_threats,
                        pairing_defense_cells,
                        shortest_path_key_cells, shortest_path_key_weights)
from hex_ai import winning_moves
from hex_board import BLUE, HexBoard, RED


class TacticsTest(unittest.TestCase):
    @staticmethod
    def _true_double_threat_board():
        board = HexBoard()
        for cell in ((2, 10), (8, 0), (7, 1), (6, 3), (6, 5),
                     (6, 6), (5, 7), (3, 8), (4, 8), (2, 9)):
            board.place(cell[0], cell[1], RED)
        return board

    @staticmethod
    def _red_double_column_board():
        board = HexBoard()
        for row in range(10):
            board.place(0, row, RED)
            board.place(10, row, RED)
        return board

    @staticmethod
    def _double_bridge_board():
        board = HexBoard()
        for cell in ((10, 0), (6, 4), (9, 4), (10, 5),
                     (7, 6), (8, 6), (5, 7), (10, 7), (2, 8)):
            board.place(cell[0], cell[1], RED)
        return board

    def test_standard_bridge_detection_and_scoring(self):
        board = HexBoard()
        board.place(0, 0, RED)
        board.place(1, 1, RED)
        bridges = find_bridges(board, RED)
        self.assertEqual(len(bridges), 1)
        cells = set(bridges[0][2])
        self.assertEqual(cells, {(1, 0), (0, 1)})
        states = find_bridge_states(board, RED)
        self.assertEqual(states[0]["kind"], "bridge")
        scores = bridge_score_map(board, RED)
        self.assertEqual(scores[(1, 0)], BRIDGE_WEIGHT)
        self.assertEqual(scores[(0, 1)], BRIDGE_WEIGHT)

    def test_occupied_bridge_point_creates_mustplay(self):
        board = HexBoard()
        board.place(0, 0, RED)
        board.place(1, 1, RED)
        board.place(1, 0, BLUE)
        self.assertEqual(bridge_mustplay_cells(board, RED), {(0, 1)})
        self.assertEqual(bridge_score_map(board, RED)[(0, 1)], MUSTPLAY_WEIGHT)
        self.assertEqual(find_bridges(board, RED), [])

    def test_double_bridge_cell_gets_extra_weight(self):
        board = self._double_bridge_board()
        cells = double_bridge_cells(board, RED)
        self.assertIn((9, 5), cells)
        self.assertGreaterEqual(
            bridge_score_map(board, RED)[(9, 5)],
            BRIDGE_WEIGHT + DOUBLE_BRIDGE_WEIGHT,
        )

    def test_boundary_bridge_bonus(self):
        board = HexBoard()
        board.place(5, 0, RED)
        self.assertGreater(boundary_bridge_bonus(board, 4, 0, RED), 0)
        self.assertEqual(boundary_bridge_bonus(board, 5, 5, RED), 0)

    def test_bridge_detection_does_not_mutate_board(self):
        board = self._double_bridge_board()
        before = [row[:] for row in board.grid]
        find_bridge_states(board, RED)
        bridge_score_map(board, RED)
        double_bridge_cells(board, RED)
        self.assertEqual(board.grid, before)

    def test_hex_distance(self):
        self.assertEqual(hex_distance((0, 0), (1, 1)), 2)
        self.assertEqual(hex_distance((0, 0), (1, 0)), 1)

    def test_opponent_single_threat(self):
        board = HexBoard()
        for row in range(10):
            board.place(0, row, RED)
        self.assertEqual(opponent_threats(board, BLUE), ((0, 10),))

    def test_double_threat_detection(self):
        board = self._true_double_threat_board()
        self.assertEqual(winning_moves(board, RED), [])
        self.assertTrue(creates_double_threat(board, 6, 4, RED))
        self.assertIn((6, 4), find_double_threat_moves(board, RED))
        self.assertFalse(creates_double_threat(board, 0, 0, RED))

    def test_multiple_threat_best_defense_is_deterministic(self):
        board = self._red_double_column_board()
        threats = opponent_threats(board, BLUE)
        self.assertGreaterEqual(len(threats), 2)
        first = block_multiple_threats(board, BLUE)
        second = block_multiple_threats(board, BLUE)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)

    def test_opponent_double_threat_replies_are_detected(self):
        board = self._true_double_threat_board()
        first = opponent_double_threat_replies(board, BLUE, limit=30)
        second = opponent_double_threat_replies(board, BLUE, limit=30)
        self.assertEqual(first, ((6, 4),))
        self.assertEqual(first, second)
        self.assertTrue(all(board.is_empty(*cell) for cell in first))

    def test_key_path_cells_and_weights(self):
        board = HexBoard()
        cells = shortest_path_key_cells(board, RED)
        weights = shortest_path_key_weights(board, RED)
        self.assertEqual(cells, key_path_cells(board, RED))
        self.assertTrue(cells)
        self.assertEqual(weights[(0, 0)], 2)
        self.assertTrue(all(board.is_empty(*cell) for cell in cells))

    def test_dead_cell_patterns_and_corner_safety(self):
        board = HexBoard()
        # 顶边 (5, 0) 的下邻 (5, 1) 与 (4, 1) 被蓝方占据 -> 形成 2红(顶边)+2蓝(对侧) 死格
        board.place(5, 1, BLUE)
        board.place(4, 1, BLUE)
        self.assertTrue(is_dead_cell(board, 5, 0))
        self.assertIn((5, 0), dead_cells(board))

        # 内部同色 4 连邻死格：围绕 (5, 5) 的前 4 个顺时针邻居全为红
        for q, r in ((5, 4), (6, 4), (6, 5), (5, 6)):
            board.place(q, r, RED)
        self.assertTrue(is_dead_cell(board, 5, 5))

        # 四角格保守不被判定为死格
        for corner in ((0, 0), (10, 0), (0, 10), (10, 10)):
            self.assertFalse(is_dead_cell(board, *corner))

    def test_edge_bridge_mustplay_and_bridge_extensions(self):
        board = HexBoard()
        # 红方在顶边 2 路 (5, 1)，蓝方入侵 (5, 0) -> 必防点为 (6, 0)
        board.place(5, 1, RED)
        board.place(5, 0, BLUE)
        self.assertEqual(edge_bridge_mustplay_cells(board, RED), {(6, 0)})

        # 中心红子 (5, 5) 的 6 个标准跳格桥接延伸点应全部存在
        ext_board = HexBoard()
        ext_board.place(5, 5, RED)
        extensions = bridge_extension_cells(ext_board, RED)
        self.assertEqual(
            extensions,
            {(6, 3), (7, 4), (6, 6), (4, 7), (3, 6), (4, 4)},
        )

    def test_edge3_bridge_mustplay_cells_red_and_blue(self):
        # 红方顶边 3 路 (4, 2)，蓝方侵入左翼 (4, 1) -> 保边反击点 (5, 1)
        red_top = HexBoard()
        red_top.place(4, 2, RED)
        red_top.place(4, 1, BLUE)
        self.assertEqual(edge3_bridge_mustplay_cells(red_top, RED), {(5, 1)})

        # 红方底边 3 路 (6, 8)，蓝方侵入右翼 (6, 9) -> 保边反击点 (5, 9)
        red_bot = HexBoard()
        red_bot.place(6, 8, RED)
        red_bot.place(6, 9, BLUE)
        self.assertEqual(edge3_bridge_mustplay_cells(red_bot, RED), {(5, 9)})

        # 蓝方左边 3 路 (2, 4)，红方侵入上翼 (1, 4) -> 保边反击点 (1, 5)
        blue_left = HexBoard()
        blue_left.place(2, 4, BLUE)
        blue_left.place(1, 4, RED)
        self.assertEqual(edge3_bridge_mustplay_cells(blue_left, BLUE), {(1, 5)})

        # 蓝方右边 3 路 (8, 6)，红方侵入下翼 (9, 6) -> 保边反击点 (9, 5)
        blue_right = HexBoard()
        blue_right.place(8, 6, BLUE)
        blue_right.place(9, 6, RED)
        self.assertEqual(edge3_bridge_mustplay_cells(blue_right, BLUE), {(9, 5)})

    def test_ladder_tactical_cells_blocks_first_line_and_breaks_second_line(self):
        # 1 路贴壁快道：红沿 A 列 (0, 10)->(0, 9) 向上推进，蓝在 (1, 9) 跟爬
        wall = HexBoard()
        wall.place(0, 10, RED)
        wall.place(0, 9, RED)
        wall.place(1, 9, BLUE)
        boost, penalty = ladder_tactical_cells(wall, BLUE)
        self.assertIn((0, 8), boost)
        self.assertIn((1, 8), penalty)

        # 2 路平行边梯：红沿底边 2 路 (2, 9)->(3, 9) 向右推，蓝在底边 (2, 10)->(3, 10) 跟爬
        edge2 = HexBoard()
        edge2.place(2, 9, RED)
        edge2.place(3, 9, RED)
        edge2.place(2, 10, BLUE)
        edge2.place(3, 10, BLUE)
        boost2, penalty2 = ladder_tactical_cells(edge2, BLUE)
        self.assertIn((4, 9), boost2)
        self.assertIn((4, 10), penalty2)

    def test_critical_cut_cells_detects_two_distance_collapse(self):
        # 蓝方筑横墙仅在 (5, 5) 留缺口，若蓝再占 (5, 5) 则红方全局断路
        board = HexBoard()
        for q in range(11):
            if q != 5:
                board.place(q, 5, BLUE)
        before = [row[:] for row in board.grid]
        alerts = critical_cut_cells(board, RED, candidates=[(5, 5), (4, 4)], limit=4)
        self.assertIn((5, 5), alerts)
        self.assertGreaterEqual(alerts[(5, 5)], 6.0)
        self.assertEqual(board.grid, before)

    def test_pairing_win_path_disjoint_carriers_and_vc_winning_move(self):
        # 红方从 (5, 1) 沿 (-1, +2) 架设完整双空格石桥到 (1, 9)，配上下 2 路边桥 -> 两两载体不相交必胜
        red_chain = HexBoard()
        for q, r in ((5, 1), (4, 3), (3, 5), (2, 7), (1, 9)):
            red_chain.place(q, r, RED)
        carriers = find_pairing_win_path(red_chain, RED)
        self.assertIsNotNone(carriers)
        used = set()
        for pair in carriers:
            self.assertEqual(len(pair), 2)
            for cell in pair:
                self.assertNotIn(cell, used)
                used.add(cell)
        self.assertTrue(has_pairing_win(red_chain, RED))
        self.assertEqual(pairing_defense_cells(red_chain, BLUE), used)

        # 破坏其中一座石桥的唯一空位后，应不再误判为必胜
        broken = red_chain.clone()
        broken.place(*carriers[0][0], BLUE)
        self.assertFalse(has_pairing_win(broken, RED))

        # 蓝方横向 (+2, -1) 配对必胜链：缺 (9, 1) 一步即可建立左-右配对必胜
        blue_almost = HexBoard()
        for q, r in ((1, 5), (3, 4), (5, 3), (7, 2)):
            blue_almost.place(q, r, BLUE)
        self.assertFalse(has_pairing_win(blue_almost, BLUE))
        vc_move = find_vc_winning_move(blue_almost, BLUE, candidates=[(9, 1), (8, 2)])
        self.assertEqual(vc_move, (9, 1))
        blue_almost.place(*vc_move, BLUE)
        self.assertTrue(has_pairing_win(blue_almost, BLUE))

        # 角格安全：物理连通直接返回空元组 ()
        corner_win = HexBoard()
        for r in range(11):
            corner_win.place(0, r, RED)
        self.assertEqual(find_pairing_win_path(corner_win, RED), ())


if __name__ == "__main__":
    unittest.main(verbosity=2)
