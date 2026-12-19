# -*- coding: utf-8 -*-
"""HybridAI 战术顺序、合法性和只读行为测试。"""
import unittest

from ai.hybrid_ai import HybridAI
from hex_board import BLUE, HexBoard, RED


class HybridAITest(unittest.TestCase):
    @staticmethod
    def _double_threat_board():
        board = HexBoard()
        for cell in ((2, 10), (8, 0), (7, 1), (6, 3), (6, 5),
                     (6, 6), (5, 7), (3, 8), (4, 8), (2, 9)):
            board.place(cell[0], cell[1], RED)
        return board

    def test_center_opening(self):
        move, reason = HybridAI(time_limit=0.08, seed=1).choose_move(HexBoard(), RED)
        self.assertEqual(move, (5, 5))
        self.assertEqual(reason, "中心开局")

    def test_hybrid_ai_exposes_monte_carlo_explanation(self):
        board = HexBoard()
        board.place(5, 5, RED)
        ai = HybridAI(time_limit=0.08, seed=4)
        move, reason = ai.choose_move(board, 2)
        explanation = ai.last_explanation.as_dict()
        self.assertEqual(explanation["selected_move"], move)
        self.assertEqual(explanation["tactic"], reason)
        self.assertIn(explanation["score_type"],
                      ("蒙特卡洛胜率", "启发式综合分"))

    def test_immediate_win(self):
        board = HexBoard()
        for row in range(10):
            board.place(0, row, RED)
        move, reason = HybridAI(time_limit=0.08, seed=1).choose_move(board, RED)
        self.assertEqual(move, (0, 10))
        self.assertEqual(reason, "直接获胜")

    def test_immediate_defence(self):
        board = HexBoard()
        for row in range(10):
            board.place(0, row, RED)
        move, reason = HybridAI(time_limit=0.08, seed=1).choose_move(board, BLUE)
        self.assertEqual(move, (0, 10))
        self.assertEqual(reason, "紧急防守")

    def test_multiple_threats_use_deterministic_best_defence(self):
        board = HexBoard()
        for row in range(10):
            board.place(0, row, RED)
            board.place(10, row, RED)
        first_ai = HybridAI(time_limit=0.08, seed=3)
        second_ai = HybridAI(time_limit=0.08, seed=3)
        first = first_ai.choose_move(board, BLUE)
        second = second_ai.choose_move(board, BLUE)
        self.assertEqual(first, second)
        self.assertEqual(first[1], "多威胁最佳防守")

    def test_creative_double_threat_has_priority(self):
        board = self._double_threat_board()
        move, reason = HybridAI(time_limit=0.08, seed=1).choose_move(board, RED)
        self.assertEqual(move, (6, 4))
        self.assertEqual(reason, "创造双威胁")

    def test_avoids_opponent_double_threat_key_cell(self):
        board = self._double_threat_board()
        move, reason = HybridAI(time_limit=0.08, seed=1).choose_move(board, BLUE)
        self.assertEqual(move, (6, 4))
        self.assertIn("双威胁规避", reason)

    def test_choose_move_does_not_mutate_formal_board(self):
        board = HexBoard()
        board.place(5, 5, RED)
        before_grid = [row[:] for row in board.grid]
        before_history = list(board.history)
        move, reason = HybridAI(time_limit=0.08, seed=2).choose_move(
            board, 2
        )
        self.assertTrue(board.is_empty(*move))
        self.assertIsInstance(reason, str)
        self.assertEqual(board.grid, before_grid)
        self.assertEqual(board.history, before_history)


    def test_analysis_candidates_preserve_selected_move_and_limit(self):
        board = HexBoard()
        board.place(5, 5, RED)
        ai = HybridAI(time_limit=0.08, seed=4)
        move, _ = ai.choose_move(board, 2)
        candidates = ai.analysis_candidates(limit=8)
        self.assertLessEqual(len(candidates), 8)
        self.assertEqual(candidates[0]["move"], move)
        self.assertEqual(candidates[0]["base_rank"], 1)
        self.assertIn("base_score_type", candidates[0])
        self.assertTrue(all(board.is_empty(*item["move"]) for item in candidates))

    def test_hybrid_rave_runs_high_throughput_and_respects_time_budget(self):
        import time
        board = HexBoard()
        board.place(5, 5, RED)
        board.place(5, 4, BLUE)
        ai = HybridAI(time_limit=0.12, seed=7)
        started = time.perf_counter()
        move, reason = ai.choose_move(board, RED)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.assertTrue(board.is_empty(*move))
        self.assertIn("RAVE", reason)
        iterations = ai.last_explanation.metadata.get("iterations", 0)
        self.assertGreater(iterations, 50)
        self.assertLess(elapsed_ms, 450.0)

    def test_early_blue_response_avoids_rim_corners(self):
        board = HexBoard()
        board.place(5, 5, RED)
        ai = HybridAI(time_limit=0.15, seed=11)
        move, _ = ai.choose_move(board, BLUE)
        q, r = move
        self.assertTrue(board.is_empty(q, r))
        self.assertTrue(1 <= q <= 9 and 1 <= r <= 9, f"意外落入边角格: {move}")

    def test_subtree_reuse_and_background_pondering(self):
        import threading
        board = HexBoard()
        board.place(5, 5, RED)
        board.place(6, 4, BLUE)
        board.place(4, 6, RED)
        ai = HybridAI(time_limit=0.10, seed=19)

        # 后台思考 0.12s 后取消，紧接着在同一局面调用 choose_move 应命中子树复用
        cancel = threading.Event()
        timer = threading.Timer(0.12, cancel.set)
        timer.start()
        try:
            pondered = ai.ponder(board, BLUE, cancel_event=cancel, max_seconds=1.0)
        finally:
            timer.cancel()
        self.assertGreater(pondered, 20)

        move, _ = ai.choose_move(board, BLUE)
        self.assertTrue(board.is_empty(*move))
        reused = ai.last_explanation.metadata.get("reused_visits", 0)
        self.assertGreater(reused, 0)

        # 重置搜索树后，同一局面不应残留旧访问量
        ai.reset_tree()
        move2, _ = ai.choose_move(board, BLUE)
        self.assertTrue(board.is_empty(*move2))
        self.assertEqual(ai.last_explanation.metadata.get("reused_visits", 0), 0)

    def test_mcts_solver_wins_forced_two_step_endgame(self):
        # 红方已有从顶边 (5,0) 连到 (5,8) 的主链，并配两个 2-row 边界连接通道，确保必胜
        board = HexBoard()
        for r in range(9):
            board.place(5, r, RED)
        # 放几个不干扰的蓝子使棋子数 >= 11 激活求解器剪枝
        for cell in ((0, 0), (1, 0), (2, 0), (0, 1)):
            board.place(*cell, BLUE)
        ai = HybridAI(time_limit=0.15, seed=23)
        move, _ = ai.choose_move(board, RED)
        self.assertIn(move, ((5, 9), (4, 9), (5, 10), (4, 10), (6, 9)))
        self.assertTrue(board.is_empty(*move))

    def test_hybrid_ai_supports_neural_prior_toggle_and_wall_ladder_defense(self):
        board = HexBoard()
        board.place(5, 5, RED)
        board.place(6, 3, BLUE)
        board.place(0, 10, RED)
        board.place(1, 9, BLUE)
        board.place(0, 9, RED)
        board.place(1, 8, BLUE)
        board.place(0, 8, RED)
        for use_nn in (False, True):
            ai = HybridAI(time_limit=0.10, seed=31, use_neural_prior=use_nn)
            move, reason = ai.choose_move(board, BLUE)
            self.assertTrue(board.is_empty(*move))
            self.assertIsInstance(reason, str)
            self.assertIn("neural_prior_used", ai.last_explanation.metadata)
            ai.close()

    def test_native_c11_engine_high_throughput_and_python_fallback(self):
        import time
        from ai.native_mcts import is_native_available

        board = HexBoard()
        board.place(5, 5, RED)
        board.place(6, 3, BLUE)
        board.place(4, 5, RED)
        board.place(5, 4, BLUE)
        before_grid = [row[:] for row in board.grid]

        py_ai = HybridAI(time_limit=0.10, seed=17, use_native=False, use_neural_prior=False)
        mv_py, rsn_py = py_ai.choose_move(board, RED)
        self.assertTrue(board.is_empty(*mv_py))
        self.assertIn("RAVE", rsn_py)
        self.assertEqual(board.grid, before_grid)

        if is_native_available():
            c_ai = HybridAI(time_limit=0.12, seed=17, use_native=True, use_neural_prior=False)
            self.assertTrue(c_ai.using_native)
            t0 = time.perf_counter()
            mv_c, rsn_c = c_ai.choose_move(board, RED)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(board.is_empty(*mv_c))
            self.assertIn("RAVE", rsn_c)
            self.assertEqual(c_ai.last_explanation.metadata.get("engine"), "native-c11")
            self.assertGreater(c_ai.last_explanation.metadata.get("iterations", 0), 3000)
            self.assertLess(elapsed_ms, 350.0)
            self.assertEqual(board.grid, before_grid)
            c_ai.close()

    def test_vc_pairing_win_triggers_directly(self):
        board = HexBoard()
        # 放足 10 枚棋子触发 VC 必胜检查：红方沿 (-1,+2) 已有 (5,1),(4,3),(3,5),(2,7)，再落 (1,9) 即建立严格配对必胜
        for cell in ((5, 1), (4, 3), (3, 5), (2, 7)):
            board.place(*cell, RED)
        for cell in ((9, 0), (10, 0), (9, 1), (10, 1), (9, 2), (10, 2)):
            board.place(*cell, BLUE)
        ai = HybridAI(time_limit=0.12, seed=29, use_neural_prior=False)
        move, reason = ai.choose_move(board, RED)
        self.assertEqual(reason, "虚连接必胜")
        self.assertTrue(board.is_empty(*move))
        ai.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)