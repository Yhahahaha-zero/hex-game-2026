# -*- coding: utf-8 -*-
"""UI 渲染和引擎集成测试。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from game_mode import GameMode
from ui.board_renderer import BOARD_W, cell_center, pixel_to_hex
from ui.history_panel import PANEL_W
from hex_engine import STATE_GAME_OVER


class UITest(unittest.TestCase):
    def test_board_geometry_round_trip(self):
        for q in range(11):
            for r in range(11):
                x, y = cell_center(q, r)
                self.assertEqual(pixel_to_hex(x, y), (q, r))

    def test_window_has_history_panel_width(self):
        import hex_game
        self.assertEqual(hex_game.WINDOW_W, BOARD_W + PANEL_W)

    def test_ui_json_save_and_replay(self):
        import hex_game as hg
        from game_records import save_match_record

        game = hg.HexGame()
        game.start_mode(1)
        game.apply_move(5, 5, reason="one")
        game.apply_move(6, 6, reason="two")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "ui_record.json"
            saved = save_match_record(
                game.engine,
                game.mode,
                game._player_labels(),
                game.timer,
                path=path,
            )
            with patch("hex_game.latest_record", return_value=saved):
                game.start_replay()
            self.assertEqual(game.state, hg.S_REPLAY)
            self.assertEqual(game.replay.step, 0)
            game.on_space()
            self.assertEqual(game.replay.step, 1)
            game.exit_replay()
            self.assertEqual(game.state, hg.S_PLAY)

    def test_ui_displays_competition_profile_status(self):
        import hex_game as hg

        game = hg.HexGame()
        status = game._panel_status()
        profile = hg.load_competition_settings()
        self.assertIn(profile.profile_name, status)
        self.assertIn(profile.ai_engine, status)
        self.assertIn(f"mem {profile.memory_mode}", status)
        self.assertIn("200", status)
        self.assertIn("500", status)
        self.assertIn(profile.neural_model_sha256[:8], status)
        game.draw()

    def test_ui_displays_configuration_error(self):
        import hex_game as hg

        with patch.object(
            hg, "load_competition_settings",
            side_effect=RuntimeError("profile broken"),
        ):
            game = hg.HexGame()
        status = game._panel_status()
        self.assertIn("AI 配置异常", status)
        self.assertIn("profile broken", status)
        self.assertIn("competition_profile.json", status)

    def test_ui_updates_profile_and_warning_from_ai_result(self):
        import hex_game as hg
        from ai.worker import AIResult

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        color = game.engine.current_color
        result = AIResult(
            request_id=game.ai_request_id,
            color=color,
            move=(5, 5),
            reason="profile-test",
            ai_name="ConfiguredAI",
            competition_profile={
                "profile_name": "runtime-profile",
                "ai_engine": "strategic",
                "memory_mode": "assist",
                "neural_model_sha256": "e" * 64,
                "search_time_limit_ms": 120,
                "hard_move_limit_ms": 400,
            },
            configuration_warning="environment override ignored",
        )
        game._consume_ai_result(result)
        status = game._panel_status()
        self.assertIn("ConfiguredAI", status)
        self.assertIn("runtime-profile", status)
        self.assertIn("mem assist", status)
        self.assertIn("environment override ignored", status)
    def test_ai_explanation_panel_renders(self):
        import hex_game as hg

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        game.apply_move(5, 5, reason="test")
        game.last_ai_explanation = {
            "selected_move": (6, 5),
            "tactic": "double-threat",
            "score_type": "heuristic",
            "elapsed_ms": 12.5,
            "search_type": "strategy",
            "candidates": [
                {"move": (6, 5), "score": 8.2, "reason": "bridge"},
                {"move": (5, 6), "score": 6.1, "reason": "distance"},
            ],
        }
        game.draw()
        self.assertEqual(game.last_ai_explanation["selected_move"], (6, 5))

    def test_new_board_effects_and_colorblind_rendering(self):
        import hex_game as hg
        from hex_board import RED

        game = hg.HexGame()
        game.draw()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        game.apply_move(5, 5, reason="effect-test")
        game.hover = (4, 5)
        game.draw()

        game.colorblind = True
        game.renderer.set_colorblind(True)
        game.history_panel.set_palette(game.renderer.CC)
        game.draw()

        self.assertTrue(game.renderer.colorblind)
        self.assertIsNotNone(game.renderer.static_surface)
        self.assertIn(RED, game.renderer.CC)
        self.assertGreater(len(game.ripples), 0)

    def test_win_overlay_generates_confetti(self):
        import hex_game as hg
        from hex_board import RED

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        for row in range(11):
            game.apply_move(0, row)
            if row < 10:
                game.apply_move(10, row)
        self.assertEqual(game.state, hg.S_WIN)
        self.assertEqual(game.engine.winner_color, RED)
        self.assertTrue(game.confetti)
        game.draw()

    def test_invalid_record_sets_record_error_message(self):
        import hex_game as hg

        game = hg.HexGame()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "broken.json"
            path.write_text('{"schema_version": 2, "games": [', encoding="utf-8")
            with patch("hex_game.latest_record", return_value=path):
                game.start_replay()
        self.assertNotEqual(game.state, hg.S_REPLAY)
        self.assertTrue(game.panel_message.startswith("记录异常"))

    def test_hex_game_uses_engine_for_moves_and_win(self):
        import hex_game as hg
        from hex_board import RED

        game = hg.HexGame()
        game.start_mode(1)
        self.assertEqual(game.engine.state, "playing")
        self.assertEqual(game.mode, GameMode.HUMAN_VS_HUMAN)
        self.assertEqual(game.timer.active_color, hg.RED)
        self.assertFalse(game.apply_move(5, 5, reason="engine-test"))
        self.assertEqual(len(game.engine.move_history), 1)
        self.assertEqual(game.engine.move_history[0]["reason"], "engine-test")
        self.assertEqual(game.engine.current_color, hg.BLUE)
        self.assertEqual(game.timer.active_color, hg.BLUE)

        column = hg.HexGame()
        column.start_mode(1)
        for row in range(11):
            won = column.apply_move(0, row)
            if row < 10:
                self.assertFalse(won)
                self.assertFalse(column.apply_move(10, row))
            else:
                self.assertTrue(won)
        self.assertEqual(column.engine.state, STATE_GAME_OVER)
        self.assertEqual(column.engine.winner_color, RED)
        self.assertEqual(column.winner, RED)
        self.assertEqual(column.match_scores, [1, 0])


    def test_analysis_button_layout_and_panel_actions(self):
        import hex_game as hg

        game = hg.HexGame()
        self.assertGreaterEqual(
            game.history_panel.analysis_button.top,
            game.history_panel.replay_button.bottom + 4,
        )
        self.assertLess(game.history_panel.analysis_button.bottom, 264)

        game.analysis_panel.draw(
            game.screen,
            status="complete",
            analysis={
                "summary": "测试局面摘要",
                "priority": "defense",
                "threats": [{
                    "move": [4, 5],
                    "severity": "high",
                    "reason": "关键阻断点",
                }],
                "candidates": [{
                    "move": [5, 4],
                    "preference": "prefer",
                    "pros": "改善连接",
                    "cons": "防守压力",
                }],
                "warnings": ["主观值不是胜率"],
                "subjective_confidence": 0.7,
            },
            error="",
            model_name="mock-model",
            elapsed_ms=12.5,
            position_id="hex1-test-position",
        )
        self.assertTrue(game.analysis_panel.visible)
        self.assertGreater(game.analysis_panel.panel_rect.width, 0)
        self.assertEqual(
            game.analysis_panel.handle_click(game.analysis_panel.retry_button.center),
            "retry",
        )
        self.assertEqual(
            game.analysis_panel.handle_click(game.analysis_panel.close_button.center),
            "close",
        )
        self.assertFalse(game.analysis_panel.visible)

    def test_analysis_panel_renders_loading_error_and_disabled_states(self):
        import hex_game as hg

        game = hg.HexGame()
        for status in ("loading", "error", "disabled", "stale"):
            with self.subTest(status=status):
                game.analysis_panel.draw(
                    game.screen,
                    status=status,
                    analysis=None,
                    error="测试状态",
                    model_name="",
                    elapsed_ms=None,
                    position_id="hex1-test",
                )
                self.assertTrue(game.analysis_panel.visible)
                game.analysis_panel.hide()

    def test_analysis_button_click_starts_mock_analysis(self):
        import hex_game as hg
        from ai.analysis_result import AnalysisResult

        class Advisor:
            def analyze(self, observation):
                return AnalysisResult(
                    schema_version=1,
                    prompt_version="ui-test-v1",
                    position_id=observation["position_id"],
                    summary="按钮触发的分析",
                    priority="balanced",
                    model_name="ui-mock",
                    elapsed_ms=1.0,
                )

        game = hg.HexGame(analysis_advisor_factory=Advisor)
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        game.on_click(game.history_panel.analysis_button.center)
        worker = game.analysis_worker
        self.assertIsNotNone(worker)
        self.assertTrue(worker.join(1.0))
        self.assertTrue(game.update_analysis())
        self.assertEqual(game.analysis_status, "complete")
        self.assertEqual(game.last_analysis["summary"], "按钮触发的分析")
        game.draw()
        game.on_click(game.analysis_panel.close_button.center)
        self.assertFalse(game.analysis_panel.visible)

    def test_analysis_button_is_full_width_and_vision_removed(self):
        import hex_game as hg

        game = hg.HexGame()
        panel = game.history_panel
        self.assertFalse(hasattr(panel, "vision_button"))
        self.assertFalse(hasattr(game, "vision_panel"))
        self.assertEqual(panel.analysis_button.left, panel.undo_button.left)
        self.assertEqual(panel.analysis_button.right, panel.save_button.right)
        self.assertGreater(panel.analysis_button.width, panel.undo_button.width)

    def test_replay_win_path_and_game_switch(self):
        import hex_game as hg
        from game_records import save_match_record

        game = hg.HexGame()
        game.start_mode(1)
        for row in range(11):
            game.apply_move(0, row)
            if row < 10:
                game.apply_move(10, row)
        game.advance_match()
        game.apply_move(5, 5)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "two_games.json"
            saved = save_match_record(
                game.engine,
                game.mode,
                game._player_labels(),
                game.timer,
                path=path,
            )
            with patch("hex_game.latest_record", return_value=saved):
                game.start_replay()
            self.assertEqual(game.replay.game_no, 2)
            self.assertTrue(game.replay_switch_game())
            self.assertEqual(game.replay.game_no, 1)
            game.replay.goto(game.replay.total_moves)
            self.assertIsNotNone(game.replay.win_path)
            game.draw()

    def test_start_screen_uses_canvas_mouse_coords_when_scaled(self):
        import hex_game as hg

        game = hg.HexGame()
        game._resize_window(600, 650)
        with patch.object(game, "_to_canvas", wraps=game._to_canvas) as spy:
            game.draw()
            self.assertGreaterEqual(spy.call_count, 1)

    def test_match_end_click_outside_dismisses_without_reset_and_live_replay_works(self):
        import hex_game as hg

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        # 完成第 1 局与第 2 局
        for _ in range(2):
            for row in range(11):
                game.apply_move(0, row)
                if row < 10:
                    game.apply_move(10, row)
            game.advance_match()
        self.assertEqual(game.state, hg.S_MATCH_END)
        game.draw()
        self.assertFalse(game.overlay_dismissed)
        self.assertGreaterEqual(len(game.overlay_buttons), 6)

        # 点击弹窗外棋盘空白：仅收起弹窗看胜路，绝不清空重置对局
        game.on_click((10, 10))
        self.assertEqual(game.state, hg.S_MATCH_END)
        self.assertTrue(game.overlay_dismissed)
        game.draw()

        # 按空格在 S_MATCH_END 不应误清空对局，而是重新展开总结算
        game.on_space()
        self.assertEqual(game.state, hg.S_MATCH_END)
        self.assertFalse(game.overlay_dismissed)
        game.draw()

        # 即使未手动保存 JSON，也可直接从内存复盘本场两局并无损返回 S_MATCH_END
        self.assertTrue(game.start_replay())
        self.assertEqual(game.state, hg.S_REPLAY)
        self.assertEqual(game.replay.available_games, (1, 2))
        game.exit_replay()
        self.assertEqual(game.state, hg.S_MATCH_END)

        # 点“同模式再来”保持当前模式重开，点“返回主页”回到 S_START
        game._run_overlay_action("rematch")
        self.assertEqual(game.state, hg.S_PLAY)
        self.assertEqual(game.mode, GameMode.HUMAN_VS_HUMAN)
        self.assertEqual(game.game_no, 1)

        game._run_overlay_action("home")
        self.assertEqual(game.state, hg.S_START)

    def test_start_screen_difficulty_selector_and_ponder_lifecycle(self):
        import hex_game as hg

        game = hg.HexGame()
        game.draw()
        self.assertEqual(len(game.difficulty_buttons), 5)
        self.assertEqual(game.ai_difficulty, "competition")

        # 确认难度按钮彼此不重叠，且不与 4 张模式卡片重叠
        for idx, (rect, _) in enumerate(game.difficulty_buttons):
            for other_rect, _ in game.difficulty_buttons[idx + 1:]:
                self.assertFalse(rect.colliderect(other_rect))
            for mode_rect, _ in game.mode_buttons:
                self.assertFalse(rect.colliderect(mode_rect))

        # 依次点击各档位，确认难度与单步限时正确切换
        expected_keys = ("easy", "medium", "competition", "master")
        for (rect, key), expected in zip(game.difficulty_buttons, expected_keys):
            self.assertEqual(key, expected)
            game.on_click(rect.center)
            self.assertEqual(game.ai_difficulty, expected)

        # 以“大师档”开启人机对战，验证 800ms 限时加载器与人类回合后台思考生命周期
        game.start_mode(GameMode.HUMAN_RED_VS_AI)
        self.assertEqual(game.state, hg.S_PLAY)
        self.assertEqual(game.ai_difficulty, "master")
        loader = game._make_ai_loader()
        self.assertIsNotNone(loader)
        master_ai, _ = loader()
        game.ai = master_ai
        self.assertAlmostEqual(master_ai.time_limit, 0.80, places=2)

        # 双方各落一子后轮到人类思考，启动并安全终止后台思考线程
        game.apply_move(5, 5)
        game.apply_move(6, 4)
        self.assertTrue(game.is_human_turn())
        game.update_ponder()
        self.assertIsNotNone(game._ponder_thread)
        game._stop_pondering()
        self.assertIsNone(game._ponder_thread)

        # 切回竞赛默认档并验证新增“赛场Pro(2000ms)”档位与实时状态栏展示
        self.assertTrue(game.set_ai_difficulty("pro"))
        self.assertEqual(game.ai_difficulty, "pro")
        pro_loader = game._make_ai_loader()
        self.assertIsNotNone(pro_loader)
        pro_ai, _ = pro_loader()
        try:
            game.ai = pro_ai
            game.competition_profile = getattr(pro_ai, "competition_profile", None)
            status_lines = game._competition_status_lines()
            if getattr(pro_ai, "using_gpu_puct", False):
                self.assertGreaterEqual(pro_ai.time_limit, 2.00)
                self.assertTrue(pro_ai.adaptive_time)
                self.assertIn("RTX5060 GPU-PUCT", status_lines[2])
            else:
                self.assertAlmostEqual(pro_ai.time_limit, 2.00, places=2)
                self.assertEqual(pro_ai.candidate_limit, 60)
                self.assertTrue(pro_ai.use_value_lookahead)
                self.assertIn("2000", status_lines[3])
                if getattr(pro_ai, "_active_prior_backend", None) == "v6-onnx":
                    self.assertIn("HexNetV6 ONNX", status_lines[2])
        finally:
            pro_ai.close()

        game.set_ai_difficulty("competition")
        self.assertEqual(game.ai_difficulty, "competition")
        game.reset_match(show_intro=True)
        self.assertEqual(game.state, hg.S_START)
        self.assertIsNone(game._ponder_thread)

    def test_match_end_preserves_timer_ms_labels_mcts_stats_and_dual_ai_slots(self):
        import json
        import hex_game as hg
        from report_export import export_report_bundle

        game = hg.HexGame()
        game.start_mode(GameMode.AI_VS_AI)
        self.assertEqual(game._player_labels(), {"玩家1": "AI1", "玩家2": "AI2"})

        # 模拟两局 AI 观战结束，每局均产生耗时与搜索统计（终手战术清空 last_search_stats 仍可回退导出）
        sample_stats = (
            {"move": (5, 5), "visits": 320, "prior": 0.4, "value": 0.62},
            {"move": (6, 4), "visits": 210, "prior": 0.3, "value": 0.55},
        )
        for _ in range(2):
            game.last_search_stats = sample_stats
            game._last_nonempty_search_stats = sample_stats
            for row in range(11):
                game.apply_move(0, row, reason="ai-step", elapsed_ms=123.4)
                if row < 10:
                    game.apply_move(10, row, reason="ai-step", elapsed_ms=98.7)
            game.last_search_stats = ()
            game.timer.totals[hg.RED] = 12.5
            game.timer.totals[hg.BLUE] = 9.8
            game.advance_match()

        self.assertEqual(game.state, hg.S_MATCH_END)
        # 终局不得把计时器或候选统计清零
        snap = game.timer.snapshot()
        self.assertGreater(snap[hg.RED], 0.0)
        self.assertGreater(snap[hg.BLUE], 0.0)
        self.assertTrue(all(m["ms"] > 0.0 for m in game.engine.history))

        with tempfile.TemporaryDirectory() as temp_dir:
            def export_to_temp(*args, **kwargs):
                kwargs["output_dir"] = Path(temp_dir)
                return export_report_bundle(*args, **kwargs)
            with patch("hex_game.export_report_bundle", side_effect=export_to_temp):
                game.export_report()
            paths = game.last_report_paths
            self.assertIsNotNone(paths["mcts_csv"])
            self.assertTrue(paths["mcts_csv"].exists())
            summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
            self.assertEqual(summary["players"], {"玩家1": "AI1", "玩家2": "AI2"})
            self.assertIn("AI1", summary["match_score"])
            self.assertGreater(summary["timers_seconds"]["红"], 0.0)
            moves_text = paths["moves_csv"].read_text(encoding="utf-8-sig")
            self.assertIn("AI1", moves_text)
            self.assertIn("123.4", moves_text)

        # 验证 AI_VS_AI 的双侧独立加载器产生不同种子的独立实例
        game.set_ai_difficulty("master")
        ai1, _ = game._make_ai_loader(player_id=1)()
        ai2, _ = game._make_ai_loader(player_id=2)()
        self.assertIsNot(ai1, ai2)
        self.assertNotEqual(ai1.seed, ai2.seed)

    def test_practical_keyboard_coord_entry_and_ai_auto_reply(self):
        import pygame
        import hex_game as hg

        class FixedReplyAI:
            name = "FixedReplyAI"

            def choose_move(self, board, player):
                return (6, 3), "测试应子"

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_RED_VS_AI)
        self.assertEqual(game._player_labels(), {"玩家1": "玩家1", "玩家2": "AI"})
        self.assertEqual(GameMode.HUMAN_RED_VS_AI.label, "人机对战 · 玩家执红")
        self.assertNotIn("对方", GameMode.HUMAN_RED_VS_AI.description)
        self.assertNotIn("对方", GameMode.HUMAN_BLUE_VS_AI.description)

        # 空缓冲时按 C 不被坐标输入吞掉，保留给色盲快捷键
        self.assertFalse(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c)))

        # 键入 10C：第 10 行 C 列 -> (q=2, r=9)，输入中的 C 应正确进入坐标缓冲
        self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1)))
        self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_0)))
        self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c)))
        self.assertEqual(game.coord_input, "10C")
        self.assertEqual(game.preview_coord_cell(), (2, 9))
        game.draw()

        # Esc 清空缓冲
        self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)))
        self.assertEqual(game.coord_input, "")

        # 键盘输入红方 6F (5,5) 并回车确认 -> 自动触发 AI 执蓝应子
        for k in (pygame.K_6, pygame.K_f, pygame.K_RETURN):
            self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=k)))
        self.assertEqual(game.board.grid[5][5], hg.RED)
        self.assertEqual(game.engine.history[-1]["reason"], "")
        self.assertFalse(game.is_human_turn())

        # AI 自动落子并更新 last_ai_move 播报
        game.ai = FixedReplyAI()
        game.update_ai()
        self.assertIsNotNone(game.ai_worker)
        game.ai_worker.join(2.0)
        game.update_ai()
        game.ai_act_at = 0
        game.update_ai()
        self.assertEqual(game.board.grid[3][6], hg.BLUE)
        self.assertIsNotNone(game.last_ai_move)
        self.assertEqual(game.last_ai_move[:3], (6, 3, hg.BLUE))
        game.draw()

        # 重复录入已被占据的 6F 应被拦截并给出提示
        for k in (pygame.K_6, pygame.K_f, pygame.K_RETURN):
            self.assertTrue(game.handle_coord_key(pygame.event.Event(pygame.KEYDOWN, key=k)))
        self.assertIn("已有棋子", game.coord_error)
        self.assertTrue(game.is_human_turn())

    def test_stage2_per_game_timers_dedup_save_notation_and_replay_jump(self):
        import json
        import pygame
        import hex_game as hg
        from report_export import export_report_bundle

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        # 完成第 1 局并记录第 1 局计时
        for row in range(11):
            game.apply_move(0, row)
            if row < 10:
                game.apply_move(10, row)
        game.timer.totals[hg.RED] = 5.5
        game.timer.totals[hg.BLUE] = 4.2
        game.advance_match()
        self.assertIn(1, game.game_timers)
        self.assertGreater(game.game_timers[1][hg.RED], 0.0)

        # 第 2 局落几手测试防重复保存与顶部快捷按钮
        game.apply_move(5, 5)
        game.apply_move(6, 4)
        game.draw()
        self.assertEqual(len(game.top_buttons), 2)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rec_dir = root / "records"
            with patch("game_records.RECORD_DIR", rec_dir):
                game.save_record()
                first_path = game.last_record_path
                game.save_record()
                self.assertEqual(game.last_record_path, first_path)
                self.assertIn("无变化", game.panel_message)
                self.assertEqual(len(list(rec_dir.glob("*.json"))), 1)

            saved_doc = json.loads(first_path.read_text(encoding="utf-8"))
            self.assertIn("game_timers_seconds", saved_doc)
            self.assertIn("1", saved_doc["game_timers_seconds"])

            def export_to_temp(*args, **kwargs):
                kwargs["output_dir"] = root / "reports"
                return export_report_bundle(*args, **kwargs)
            with patch("hex_game.export_report_bundle", side_effect=export_to_temp):
                game.export_report()
            self.assertGreaterEqual(len(game.last_report_paths["notation_files"]), 1)
            self.assertTrue(game.last_report_paths["notation_files"][0].exists())

        # 复盘模式下点击历史行跳手与 |< / >| 按钮
        self.assertTrue(game.start_replay(prefer_live=True))
        game.draw()
        self.assertGreaterEqual(len(game.history_panel.history_row_rects), 2)
        first_row_rect, target_step = game.history_panel.history_row_rects[0]
        game.on_click(first_row_rect.center)
        self.assertEqual(game.replay.step, target_step)
        game.on_click(game.history_panel.replay_end_button.center)
        self.assertEqual(game.replay.step, game.replay.total_moves)
        game.on_click(game.history_panel.replay_start_button.center)
        self.assertEqual(game.replay.step, 0)
        game.exit_replay()

        # 点击顶部“主页”按钮返回 S_START
        game.draw()
        home_rect = next(r for r, act in game.top_buttons if act == "home")
        game.on_click(home_rect.center)
        self.assertEqual(game.state, hg.S_START)

    def test_board_polish_live_card_replay_scroll_undo_cleanup_and_overlays(self):
        import numpy as np
        import pygame
        import hex_game as hg
        from ai.worker import AIWorker

        game = hg.HexGame()
        game.start_mode(GameMode.HUMAN_BLUE_VS_AI)

        # 1. AI 先手第 1 手不可单独悔棋；正常人机一回合后悔棋清理过期热图/主变/胜率
        game.apply_move(5, 5, reason="中心开局")
        self.assertFalse(game.undo_move())
        self.assertIn("AI 先手第 1 手", game.panel_message)

        game.apply_move(6, 3)
        game.last_ownership = np.full((11, 11), 0.7, dtype=np.float32)
        game.last_pv = ((4, 6), (5, 4))
        game.eval_red_prob = 0.65
        self.assertTrue(game.undo_move())
        self.assertIsNone(game.last_ownership)
        self.assertEqual(game.last_pv, ())
        self.assertIsNone(game.eval_red_prob)

        # 2. 切难度显式释放旧 AI（防止 480MB C11 内存池堆积）
        closed = []
        class _DummyAI:
            def close(self):
                closed.append(True)
        game.ai = _DummyAI()
        game.set_ai_difficulty("master")
        self.assertEqual(closed, [True])
        self.assertIsNone(game.ai)

        # 3. 棋子手数、主变预演、胜率条、角格提示、领地热图在无头环境下完整渲染
        game.start_mode(GameMode.HUMAN_VS_HUMAN)
        for q, r in ((0, 0), (5, 5), (6, 3), (4, 6)):
            game.apply_move(q, r)
        game.show_move_numbers = True
        game.show_pv_overlay = True
        game.show_ownership = True
        game.last_ownership = np.linspace(0.1, 0.9, 121, dtype=np.float32).reshape(11, 11)
        game.last_pv = ((5, 4), (7, 4), (8, 2))
        game.last_pv_start_color = hg.RED
        game.eval_red_prob = 0.62
        game.hover = (0, 0)  # row-0 corner dual-edge hint (flips below to avoid A/B/C)
        game.draw()

        # 3b. 命中主变首步时自动推进并翻转执色，偏离主变时自动清空
        game.apply_move(5, 4)
        self.assertEqual(game.last_pv, ((7, 4), (8, 2)))
        self.assertEqual(game.last_pv_start_color, hg.BLUE)
        game.apply_move(10, 10)  # off-PV
        self.assertEqual(game.last_pv, ())
        self.assertIsNone(game.last_pv_start_color)
        game.undo_move()
        game.undo_move()

        # 4. AI 思考中 live search_stats 优先于旧 explanation 渲染（不再被旧解释遮挡）
        game.history_panel._draw_ai_card(
            game.screen,
            explanation={"selected_move": (5, 5), "tactic": "旧解释", "candidates": [{"move": (5, 5), "visits": 10, "score": 0.5}]},
            search_stats=({"move": (6, 4), "visits": 999, "score": 0.71},),
            ai_thinking=True,
        )

        # 5. 复盘模式自动滚动跟随 active_step，且点灰置按钮（分析/保存/导出）不误弹窗
        for r in range(1, 10):
            game.apply_move(1, r)
            game.apply_move(2, r)
        self.assertTrue(game.start_replay(prefer_live=True))
        self.assertEqual(game.state, hg.S_REPLAY)
        game.replay.goto(1)
        game.draw()
        self.assertGreater(game.history_panel._scroll_offset, 0)
        game.replay.goto(game.replay.total_moves)
        game.draw()
        self.assertEqual(game.history_panel._scroll_offset, 0)

        game.on_click(game.history_panel.analysis_button.center)
        self.assertFalse(game.analysis_panel.visible)
        game.exit_replay()

        # 6. 空输入先按字母 F 给出友好先纵后横提示，不影响 C/H 快捷键
        evt_f = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f)
        self.assertTrue(game.handle_coord_key(evt_f))
        self.assertIn("先输行号", game.coord_error)
        game.clear_coord_input()
        evt_c = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c)
        self.assertFalse(game.handle_coord_key(evt_c))

        # 7. Move-Now 软早停不置 cancelled
        w = AIWorker(game.board, hg.RED, 1)
        w.request_move_now()
        self.assertTrue(w._move_now_event.is_set())
        self.assertFalse(w.cancelled)

        # 8. CPU HexNetV6 ONNX 同步返回 ownership 热图（若 onnxruntime 可用）
        from ai.prior_v6 import get_v6_onnx_session, predict_v6_root_policy_and_ownership
        if get_v6_onnx_session() is not None:
            probs, val, own = predict_v6_root_policy_and_ownership(game.board, hg.RED)
            self.assertTrue(bool(probs))
            self.assertIsNotNone(own)
            self.assertEqual(own.shape, (11, 11))
            self.assertGreaterEqual(float(own.min()), 0.0)
            self.assertLessEqual(float(own.max()), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)