# -*- coding: utf-8 -*-
"""海克斯棋 pygame 界面：输入、协调、计时和复盘。"""
import os
import threading

import pygame

from ai.worker import AIWorker
from ai.analysis_worker import AnalysisWorker
from ai.board_observation import build_engine_observation
from ai.competition_config import load_competition_settings
from ai.llm_advisor import LLMAdvisor
from ai.llm_client import LLMDisabledError, create_llm_client
from ai.llm_config import load_llm_config
from ai.memory.collector import create_memory_collector_from_env
from ai.memory.pipeline import create_memory_pipeline_from_env
from ai.memory.trace import (
    ai_actor,
    ai_decision_trace,
    human_actor,
    human_decision_trace,
    snapshot_board,
)
from game_mode import GameMode
from game_records import (RecordValidationError, ReplaySession,
                          build_match_record, latest_record, list_records,
                          load_record, save_match_record)
from game_timer import DualGameTimer, format_seconds
from report_export import capture_screen, export_report_bundle
from hex_board import BLUE, IllegalMoveError, RED, cell_name, parse_cell
from hex_engine import (HexEngine, STATE_GAME_OVER, STATE_MATCH_OVER,
                        STATE_PLAYING)
from ui import theme
from ui.board_renderer import (BOARD_W, WINDOW_H, BoardRenderer,
                               cell_center, hex_corners, pixel_to_hex)
from ui.analysis_panel import AnalysisPanel
from ui.history_panel import HistoryPanel, PANEL_W
from ui.screen_renderer import OverlayRenderer, make_confetti
from ui.sound import SoundManager


S_START, S_PLAY, S_WIN, S_MATCH_END, S_REPLAY = range(5)
WINDOW_W = BOARD_W + PANEL_W
AI_DELAY_MS = 350
HUMAN_VS_AI_DELAY_MS = 40
WATCH_AUTO_MS = 1600
CNAMES = {RED: "红方", BLUE: "蓝方"}
AI_DIFFICULTIES = (
    ("easy", "入门", "基础规则 · 即时响应"),
    ("medium", "进阶", "战术启发 · 快速对弈"),
    ("competition", "竞赛", "12t Shared-Tree · 200ms + HexNetV6 ONNX"),
    ("master", "大师", "12t Shared-Tree · 800ms + 12s 预思考 + 价值前瞻"),
    ("pro", "赛场Pro", "无计时顶配 · 2000ms + 30s 预思考 + H-Search 25ms"),
)
FONT_DIR = r"C:\Windows\Fonts"
FONT_NAMES = {
    False: ("msyh.ttc", "simhei.ttf", "deng.ttf", "simsun.ttc"),
    True: ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "deng.ttf", "simsun.ttc"),
}


def _enable_windows_dpi_awareness():
    """在 Windows 真实显示环境下启用 DPI 感知，避免系统位图模糊缩放。"""
    if os.name != "nt" or os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def _windows_dpi_scale():
    """返回当前 Windows 系统 DPI 缩放倍数（如 150% 屏返回 1.5），无头环境返回 1.0。"""
    if os.name != "nt" or os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return 1.0
    try:
        import ctypes
        dpi = int(ctypes.windll.user32.GetDpiForSystem())
        if dpi >= 96:
            return max(1.0, min(2.0, dpi / 96.0))
    except Exception:
        pass
    return 1.0


def get_font(size, bold=False):
    """查找支持中文的系统字体。"""
    if os.name == "nt":
        for name in FONT_NAMES[bold]:
            path = os.path.join(FONT_DIR, name)
            if os.path.isfile(path):
                try:
                    return pygame.font.Font(path, size)
                except pygame.error:
                    continue
    else:
        for name in ("microsoftyahei", "msyh", "simhei", "dengxian", "simsun", None):
            if name is None:
                break
            try:
                path = pygame.font.match_font(name, bold=bold)
            except Exception:
                continue
            if path:
                return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


class HexGame:
    S_START = S_START
    S_PLAY = S_PLAY
    S_WIN = S_WIN
    S_MATCH_END = S_MATCH_END
    S_REPLAY = S_REPLAY

    """界面控制器：规则由 HexEngine 管理，AI 和绘制由独立模块完成。"""

    def __init__(self, analysis_advisor_factory=None, memory_collector=None,
                 memory_pipeline=None):
        _enable_windows_dpi_awareness()
        pygame.init()
        self.sound = SoundManager()
        self.window = pygame.display.set_mode(self._initial_window_size(), pygame.RESIZABLE)
        self.screen = pygame.Surface((WINDOW_W, WINDOW_H)).convert()
        pygame.display.set_caption("海克斯棋 Hex —— 红连上下，蓝连左右")
        self.clock = pygame.time.Clock()
        self.font_xxs = get_font(13)
        self.font_xs = get_font(15)
        self.font_s = get_font(17)
        self.font_m = get_font(21)
        self.font_l = get_font(40, bold=True)
        self.font_xl = get_font(52, bold=True)
        self.colorblind = False
        self.show_ownership = False
        self.show_move_numbers = False
        self.show_pv_overlay = False
        self.last_ownership = None
        self.last_pv = ()
        self.last_pv_start_color = None
        self.eval_red_prob = None
        try:
            from ai.gpu_puct_ai import is_gpu_puct_available
            self.gpu_puct_ready = bool(is_gpu_puct_available())
        except Exception:
            self.gpu_puct_ready = False
        self.renderer = BoardRenderer(self.font_s)
        self.history_panel = HistoryPanel()
        self.history_panel.set_fonts(self.font_m, self.font_xs, self.font_xxs)
        self.history_panel.set_palette(self.renderer.CC)
        self.overlay = OverlayRenderer(self)
        self.analysis_panel = AnalysisPanel()
        self.analysis_panel.set_fonts(self.font_m, self.font_s, self.font_xs)
        self._analysis_advisor_factory = analysis_advisor_factory
        self._analysis_advisor = None
        self.analysis_worker = None
        self._retired_analysis_workers = []
        self.analysis_request_id = 0
        self.analysis_status = "idle"
        self.analysis_error = ""
        self.last_analysis = None
        self.analysis_model = ""
        self.analysis_elapsed_ms = None
        self.analysis_position_id = ""
        self.analysis_configured = self._read_analysis_configured()
        self.memory_collector = (
            memory_collector
            if memory_collector is not None
            else create_memory_collector_from_env()
        )
        self._pending_memory_trace = None
        self.memory_pipeline = (
            memory_pipeline
            if memory_pipeline is not None
            else create_memory_pipeline_from_env()
        )
        self.timer = DualGameTimer()
        self.timer_history = []
        self.mode = None
        self.human = None
        self.ai = None
        self._ais = {1: None, 2: None}
        self.ai_status_message = ""
        self.competition_profile = None
        self.competition_profile_error = ""
        self.competition_profile_warning = ""
        self.last_ai_name = ""
        try:
            self.competition_profile = load_competition_settings().metadata()
            engine = str(self.competition_profile.get("ai_engine", ""))
            self.last_ai_name = {
                "basic": "BasicAI",
                "strategic": "StrategicAI",
                "hybrid": "HybridAI",
                "hybrid_llm": "HybridAI+LLM",
                "neural": "NeuralMCTS",
            }.get(engine, engine)
        except Exception as exc:
            self.competition_profile_error = str(exc)
            self.ai_status_message = "AI 配置异常，已回退基础 AI"
        self.ai_request_id = 0
        self.ai_worker = None
        self._ais = {1: None, 2: None}
        self._retired_workers = []
        self._ponder_thread = None
        self._ponder_cancel = None
        self._ponder_board_hash = None
        self.ai_difficulty = "competition"
        if (self.competition_profile
                and float(self.competition_profile.get("search_time_limit_ms", 0) or 0) >= 1500):
            self.ai_difficulty = "pro"
            if self.gpu_puct_ready:
                self.last_ai_name = "GPUPuctAI"
        self.difficulty_buttons = []
        self.last_search_stats = ()
        self._last_nonempty_search_stats = ()
        self.last_ai_explanation = None
        self.last_ai_move = None
        self.last_ownership = None
        self.last_pv = ()
        self.last_pv_start_color = None
        self.eval_red_prob = None
        self.coord_input = ""
        self.coord_error = ""
        self.pending_elapsed_ms = 0.0
        self.mode_buttons = []
        self.top_buttons = []
        self.overlay_buttons = []
        self.overlay_rect = pygame.Rect(0, 0, 0, 0)
        self.overlay_dismissed = False
        self.game_timers = {}
        self._last_saved_signature = None
        self.panel_message = ""
        self.replay = None
        self.replay_return_state = S_PLAY
        self.last_record_path = latest_record()
        self.last_report_paths = None
        self.match_report_dir = None
        self.engine = HexEngine("玩家1", "玩家2")
        self.reset_match(show_intro=True)

    # ---------- 引擎与计时同步 ----------
    def _player_labels(self):
        if self.mode is None:
            return {"玩家1": "玩家1", "玩家2": "玩家2"}
        return {
            "玩家1": self.player_label(1),
            "玩家2": self.player_label(2),
        }

    @staticmethod
    def _initial_window_size():
        info = pygame.display.Info()
        available_w = max(560, (info.current_w or WINDOW_W) - 40)
        available_h = max(420, (info.current_h or WINDOW_H) - 80)
        target_scale = _windows_dpi_scale()
        scale = min(target_scale, available_w / WINDOW_W, available_h / WINDOW_H)
        scale = max(0.35, scale)
        return int(round(WINDOW_W * scale)), int(round(WINDOW_H * scale))

    def _resize_window(self, width, height):
        width = max(480, int(width))
        height = max(360, int(height))
        scale = min(width / WINDOW_W, height / WINDOW_H)
        self.window = pygame.display.set_mode(
            (int(WINDOW_W * scale), int(WINDOW_H * scale)), pygame.RESIZABLE
        )

    def _to_canvas(self, pos):
        width, height = self.window.get_size()
        return (
            int(pos[0] * WINDOW_W / max(1, width)),
            int(pos[1] * WINDOW_H / max(1, height)),
        )

    def _present(self):
        scaled = pygame.transform.smoothscale(self.screen, self.window.get_size())
        self.window.blit(scaled, (0, 0))
        pygame.display.flip()

    def _sync_engine(self):
        self.board = self.engine.board
        self.game_no = self.engine.game_no
        self.red_player = 1 if self.engine.red_side == "玩家1" else 2
        scores = self.engine.match_score
        self.match_scores = [scores["玩家1"], scores["玩家2"]]
        self.turn = self.engine.current_color or self.engine.winner_color
        self.winner = self.engine.winner_color
        self.win_path = self.engine.win_path
        moves = self.engine.game_moves()
        if moves:
            move = moves[-1]
            self.last_move = (move["q"], move["r"], move["color"], move["reason"])
        else:
            self.last_move = None

    def _read_analysis_configured(self):
        if self._analysis_advisor_factory is not None:
            return True
        try:
            return bool(load_llm_config().enabled)
        except Exception:
            return False

    def _load_analysis_advisor(self):
        if self._analysis_advisor is not None:
            return self._analysis_advisor
        if self._analysis_advisor_factory is not None:
            advisor = self._analysis_advisor_factory()
        else:
            config = load_llm_config()
            if not config.enabled:
                raise LLMDisabledError(
                    "大模型尚未启用，请在 .env.local 中设置 LLM_ENABLED=1"
                )
            advisor = LLMAdvisor(
                create_llm_client(config),
                timeout=config.analysis_timeout_seconds,
                enable_thinking=config.enable_thinking,
            )
        if advisor is None:
            raise RuntimeError("分析助手初始化失败")
        self._analysis_advisor = advisor
        return advisor

    def _cancel_analysis_worker(self, timeout=0.1):
        for retired in self._retired_analysis_workers:
            retired.cancel()
        worker = self.analysis_worker
        if worker is None:
            self._prune_retired_analysis_workers()
            return True
        worker.cancel()
        stopped = worker.join(timeout)
        if not stopped:
            self._retired_analysis_workers.append(worker)
        self.analysis_worker = None
        self._prune_retired_analysis_workers()
        return stopped

    def _prune_retired_analysis_workers(self):
        self._retired_analysis_workers = [
            worker for worker in self._retired_analysis_workers
            if worker.is_alive()
        ]

    def _invalidate_analysis(self, mark_stale=False, hide=False):
        was_loading = self.analysis_worker is not None
        had_result = self.last_analysis is not None
        self._cancel_analysis_worker()
        self.analysis_request_id += 1
        self.last_analysis = None
        self.analysis_model = ""
        self.analysis_elapsed_ms = None
        self.analysis_position_id = ""
        if mark_stale and (was_loading or had_result):
            self.analysis_status = "stale"
            self.analysis_error = "局面已变化，请重新分析。"
            self.analysis_panel.show()
        else:
            self.analysis_status = "idle"
            self.analysis_error = ""
            if hide:
                self.analysis_panel.hide()

    def _current_analysis_position_id(self):
        try:
            observation = build_engine_observation(
                self.engine, history_limit=0, candidate_limit=0
            )
            return observation["position_id"]
        except Exception:
            return ""

    def _show_analysis_message(self, status, message):
        self.analysis_status = str(status)
        self.analysis_error = str(message)
        self.analysis_panel.show()

    def start_analysis(self):
        if self.analysis_worker is not None and self.analysis_worker.is_alive():
            self.analysis_panel.show()
            return False
        if self.state not in (S_PLAY, S_WIN, S_MATCH_END):
            message = (
                "复盘模式暂不支持大模型分析。"
                if self.state == S_REPLAY else
                "开始一局游戏后才能进行 AI 分析。"
            )
            self._show_analysis_message("error", message)
            return False
        try:
            observation = build_engine_observation(self.engine)
        except Exception as exc:
            self._show_analysis_message("error", f"生成棋局观察数据失败：{exc}")
            return False

        self._cancel_analysis_worker()
        self.analysis_request_id += 1
        self.analysis_status = "loading"
        self.analysis_error = ""
        self.last_analysis = None
        self.analysis_model = ""
        self.analysis_elapsed_ms = None
        self.analysis_position_id = observation["position_id"]
        self.analysis_panel.show()
        worker = AnalysisWorker(
            observation,
            self.analysis_request_id,
            advisor_loader=self._load_analysis_advisor,
        )
        self.analysis_worker = worker
        worker.start()
        self.sound.play("click")
        return True

    def close_analysis(self):
        if self.analysis_worker is not None:
            self._cancel_analysis_worker()
            self.analysis_request_id += 1
            self.analysis_status = "idle"
            self.analysis_error = ""
        self.analysis_panel.hide()

    def toggle_analysis(self):
        if self.analysis_panel.visible:
            self.close_analysis()
            return False
        return self.start_analysis()

    def update_analysis(self):
        self._prune_retired_analysis_workers()
        worker = self.analysis_worker
        if worker is None or worker.is_alive():
            return False
        self.analysis_worker = None
        result = worker.result
        if result is None or result.request_id != self.analysis_request_id:
            return False
        if result.status == "cancelled":
            if self.analysis_status != "stale":
                self.analysis_status = "idle"
                self.analysis_error = ""
            return False
        if result.status == "error":
            self.analysis_status = (
                "disabled" if result.error_type == "LLMDisabledError" else "error"
            )
            self.analysis_error = result.error or "分析失败"
            if result.error_type == "LLMDisabledError":
                self.analysis_configured = False
            self.analysis_panel.show()
            return False
        if result.status != "complete" or result.analysis is None:
            self._show_analysis_message("error", "分析结果无效")
            return False
        if result.position_id != self._current_analysis_position_id():
            self.last_analysis = None
            self._show_analysis_message("stale", "局面已变化，分析结果已过期。")
            return False

        self.last_analysis = result.analysis.as_dict()
        self.analysis_model = result.analysis.model_name
        self.analysis_elapsed_ms = result.analysis.elapsed_ms
        self.analysis_position_id = result.position_id
        self.analysis_status = "complete"
        self.analysis_error = ""
        self.analysis_configured = True
        self.analysis_panel.show()
        return True

    def _unwrap_ai(self, ai=None):
        target = self.ai if ai is None else ai
        return getattr(target, "base_ai", target) if target is not None else None

    def _close_ais(self):
        """显式释放 C11/GPU 搜索树与原生大内存池，避免频繁切换难度或模式时内存堆积。"""
        seen = set()
        for candidate in (self.ai, self._ais.get(1), self._ais.get(2)):
            for obj in (candidate, self._unwrap_ai(candidate)):
                if obj is None or id(obj) in seen:
                    continue
                seen.add(id(obj))
                closer = getattr(obj, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:
                        pass
        self.ai = None
        self._ais = {1: None, 2: None}

    def _reset_ai_tree(self):
        seen = set()
        for candidate in (self.ai, self._ais.get(1), self._ais.get(2)):
            target = self._unwrap_ai(candidate)
            if target is None or id(target) in seen:
                continue
            seen.add(id(target))
            resetter = getattr(target, "reset_tree", None)
            if callable(resetter):
                resetter()

    def _stop_pondering(self, timeout=0.15):
        if self._ponder_cancel is not None:
            self._ponder_cancel.set()
        thread = self._ponder_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._ponder_thread = None
        self._ponder_cancel = None
        self._ponder_board_hash = None

    def update_ponder(self):
        """人机模式轮到人类思考时，在后台线程预演 MCTS-RAVE 树供下步复用。"""
        if (self.state != S_PLAY or self.paused
                or self.mode not in (GameMode.HUMAN_RED_VS_AI, GameMode.HUMAN_BLUE_VS_AI)
                or not self.is_human_turn()
                or not self.board.history
                or self.ai_difficulty not in ("competition", "master", "pro")):
            if self._ponder_thread is not None:
                self._stop_pondering()
            return
        target = self._unwrap_ai()
        if target is None or not callable(getattr(target, "ponder", None)):
            return
        cur_hash = getattr(self.board, "zobrist_hash", None)
        if (self._ponder_thread is not None
                and self._ponder_thread.is_alive()
                and self._ponder_board_hash == cur_hash):
            return
        self._stop_pondering()
        snapshot = self.board.clone()
        player_to_move = self.engine.current_color
        cancel_event = threading.Event()
        max_sec = (
            60.0 if (self.ai_difficulty == "pro" and getattr(target, "using_gpu_puct", False))
            else (30.0 if self.ai_difficulty == "pro"
                  else (12.0 if self.ai_difficulty == "master" else 6.0))
        )
        thread = threading.Thread(
            target=target.ponder,
            args=(snapshot, player_to_move, cancel_event, max_sec),
            name="hex-ponder",
            daemon=True,
        )
        self._ponder_cancel = cancel_event
        self._ponder_board_hash = cur_hash
        self._ponder_thread = thread
        thread.start()

    def set_ai_difficulty(self, difficulty):
        valid = {key for key, _, _ in AI_DIFFICULTIES}
        if difficulty not in valid:
            return False
        self._stop_pondering()
        self._cancel_ai_worker()
        self._close_ais()
        self.ai_difficulty = difficulty
        self.sound.play("tick")
        return True

    def _make_ai_loader(self, player_id=1):
        difficulty = self.ai_difficulty
        seed_offset = 997 * max(0, int(player_id) - 1)
        if difficulty == "competition":
            if seed_offset == 0:
                return None
            def _load_competition_slot():
                from ai.ai_factory import create_competition_ai
                ai, settings = create_competition_ai()
                base = getattr(ai, "base_ai", ai)
                if hasattr(base, "rng") and hasattr(base, "seed") and base.seed is not None:
                    import random as _rnd
                    base.seed = int(base.seed) + seed_offset
                    base.rng = _rnd.Random(base.seed)
                return ai, settings
            return _load_competition_slot
        if difficulty == "easy":
            def _load_easy():
                from hex_ai import BasicAI
                return BasicAI(), None
            return _load_easy
        if difficulty == "medium":
            def _load_medium():
                from ai.strategic_ai import StrategicAI
                return StrategicAI(), None
            return _load_medium
        if difficulty == "master":
            def _load_master():
                from ai.hybrid_ai import HybridAI
                from ai.native_mcts import NativeSearchConfig
                base_seed = (self.competition_profile or {}).get("random_seed", 20261025)
                ai = HybridAI(
                    time_limit=0.80,
                    seed=int(base_seed) + seed_offset,
                    candidate_limit=56,
                    native_config=NativeSearchConfig(vc_time_ms=15.0),
                )
                ai.name = "HybridAI·大师"
                profile = dict(self.competition_profile or {})
                profile["profile_name"] = "master-800ms-ponder"
                profile["ai_engine"] = "hybrid"
                profile["search_time_limit_ms"] = 800
                profile["hard_move_limit_ms"] = 1200
                setattr(ai, "competition_profile", profile)
                return ai, None
            return _load_master
        if difficulty == "pro":
            def _load_pro():
                base_seed = (self.competition_profile or {}).get("random_seed", 20261219)
                try:
                    from ai.gpu_puct_ai import GPUPuctAI, PuctSearchConfig, is_gpu_puct_available
                    if is_gpu_puct_available():
                        t_ms = float((self.competition_profile or {}).get("search_time_limit_ms", 3000) or 3000)
                        t_sec = max(2.0, min(6.0, t_ms / 1000.0))
                        ai = GPUPuctAI(
                            time_limit=t_sec,
                            seed=int(base_seed) + seed_offset,
                            config=PuctSearchConfig(batch_size=48, root_vc_ms=25.0),
                            adaptive_time=True,
                            max_time_limit=8.0,
                            use_opening_book=True,
                        )
                        profile = dict(self.competition_profile or {})
                        profile["profile_name"] = "worldclass-rtx5060-puct"
                        profile["ai_engine"] = "gpu-puct"
                        profile["memory_mode"] = "off"
                        profile["search_time_limit_ms"] = int(t_sec * 1000)
                        profile["hard_move_limit_ms"] = 8000
                        setattr(ai, "competition_profile", profile)
                        return ai, None
                except Exception:
                    pass
                from ai.hybrid_ai import HybridAI
                from ai.native_mcts import NativeSearchConfig
                ai = HybridAI(
                    time_limit=2.00,
                    seed=int(base_seed) + seed_offset,
                    candidate_limit=60,
                    native_config=NativeSearchConfig(
                        num_threads=12,
                        use_shared_tree=True,
                        use_hsearch_vc=True,
                        use_inferior_fill=True,
                        vc_time_ms=25.0,
                    ),
                )
                ai.name = "HybridAI·赛场Pro"
                profile = dict(self.competition_profile or {})
                profile["profile_name"] = "unlimited-pro-2000ms"
                profile["ai_engine"] = "hybrid"
                profile["memory_mode"] = "off"
                profile["search_time_limit_ms"] = 2000
                profile["hard_move_limit_ms"] = 5000
                setattr(ai, "competition_profile", profile)
                return ai, None
            return _load_pro
        return None

    def _cancel_ai_worker(self, timeout=0.6):
        self._stop_pondering()
        for retired in self._retired_workers:
            retired.cancel()
        worker = self.ai_worker
        if worker is None:
            self._prune_retired_workers()
            return True
        worker.cancel()
        stopped = worker.join(timeout)
        if not stopped:
            self._retired_workers.append(worker)
        self.ai_worker = None
        self._prune_retired_workers()
        return stopped

    def _prune_retired_workers(self):
        self._retired_workers = [w for w in self._retired_workers if w.is_alive()]

    def _cancel_ai_request(self):
        """Cancel and invalidate the active AI request after undo."""
        self._cancel_ai_worker()
        self.ai_request_id += 1
        self.pending_move = None
        self.pending_reason = None
        self.ai_act_at = 0
        self.last_search_stats = ()
        self.last_ai_explanation = None

    def _reset_transient_state(self):
        self._stop_pondering()
        self._reset_ai_tree()
        self._invalidate_analysis(hide=True)
        self._cancel_ai_worker()
        self.timer_history = []
        self.hover = None
        self.win_at = None
        self.last_move_at = None
        self.ripples = []
        self.confetti = None
        self.paused = False
        self.pending_move = None
        self.pending_reason = None
        self.pending_elapsed_ms = 0.0
        self.ai_act_at = 0
        self.ai_request_id += 1
        self.ai_worker = None
        self.last_search_stats = ()
        self._last_nonempty_search_stats = ()
        self.last_ai_explanation = None
        self.last_ai_move = None
        self.last_ownership = None
        self.last_pv = ()
        self.last_pv_start_color = None
        self.eval_red_prob = None
        self.coord_input = ""
        self.coord_error = ""
        self._pending_memory_trace = None
        self.overlay_dismissed = False
        self.overlay_buttons = []
        self.overlay_rect = pygame.Rect(0, 0, 0, 0)

    def reset_match(self, show_intro=False):
        self._finalize_memory_before_replacement()
        self.engine = HexEngine("玩家1", "玩家2")
        self.match_report_dir = None
        self.game_timers = {}
        self._last_saved_signature = None
        self.panel_message = ""
        self._reset_transient_state()
        self._sync_engine()
        self.timer.reset()
        self.state = S_START if show_intro else S_PLAY
        self.intro_at = pygame.time.get_ticks()
        if self.state == S_PLAY:
            self._start_memory_match()
            self.timer.start(self.engine.current_color)

    def new_game(self):
        self._finalize_memory_before_replacement()
        self.engine.start_match()
        self._reset_transient_state()
        self._sync_engine()
        self.timer.reset()
        self._start_memory_match()
        self.timer.start(self.engine.current_color)
        self.state = S_PLAY

    def start_mode(self, mode):
        self._finalize_memory_before_replacement()
        self._stop_pondering()
        self._cancel_ai_worker()
        self._close_ais()
        self.mode = GameMode(mode)
        self.human = self.mode.human_player
        self.ai_status_message = ""
        self.panel_message = ""
        self.match_report_dir = None
        self.game_timers = {}
        self._last_saved_signature = None
        self.engine = HexEngine("玩家1", "玩家2")
        self._reset_transient_state()
        self._sync_engine()
        self.timer.reset()
        self._start_memory_match()
        self.timer.start(self.engine.current_color)
        self.state = S_PLAY
        self.sound.play("click")

    def player_of(self, color):
        return 1 if self.engine.side_of(color) == "玩家1" else 2

    def player_label(self, pid):
        if self.mode == GameMode.HUMAN_VS_HUMAN or self.human == pid:
            return f"玩家{pid}"
        if self.mode == GameMode.AI_VS_AI:
            return f"AI{pid}"
        return "AI"

    def is_human_color(self, color):
        """判断指定颜色当前是否由人类玩家执棋。"""
        if color not in (RED, BLUE):
            return False
        if self.mode == GameMode.HUMAN_VS_HUMAN:
            return True
        if self.mode == GameMode.AI_VS_AI:
            return False
        return self.player_of(color) == self.human
    def is_human_turn(self):
        if self.engine.state != STATE_PLAYING:
            return False
        if self.mode == GameMode.HUMAN_VS_HUMAN:
            return True
        if self.mode == GameMode.AI_VS_AI:
            return False
        return self.player_of(self.engine.current_color) == self.human

    def _memory_source_type(self):
        if self.mode == GameMode.HUMAN_VS_HUMAN:
            return "human_vs_human"
        if self.mode == GameMode.AI_VS_AI:
            return "ai_vs_ai"
        return "human_vs_ai"

    def _memory_actor_types(self):
        return {
            RED: "human" if self.is_human_color(RED) else "ai",
            BLUE: "human" if self.is_human_color(BLUE) else "ai",
        }

    def _memory_actor_metadata(self):
        actors = {}
        for color in (RED, BLUE):
            if self.is_human_color(color):
                actors[color] = human_actor(self.player_of(color))
            elif self.ai is not None:
                actors[color] = ai_actor(self.ai)
        return actors

    def _memory_call(self, method, *args, **kwargs):
        try:
            return getattr(self.memory_collector, method)(*args, **kwargs)
        except Exception as exc:
            print(f"[MEMORY] {type(exc).__name__}: {exc}")
            return None

    def _memory_context(self):
        try:
            return dict(getattr(self.memory_collector, "current_context", {}) or {})
        except Exception:
            return {}

    def _start_memory_match(self):
        if self.mode is None:
            return None
        sides = self.engine.sides_for_game(1)
        return self._memory_call(
            "start_match",
            mode_key=int(self.mode),
            mode_name=self.mode.label,
            red_team=sides[RED],
            blue_team=sides[BLUE],
            source_type=self._memory_source_type(),
            actor_types=self._memory_actor_types(),
            actor_metadata=self._memory_actor_metadata(),
        )

    def _start_memory_game(self):
        if self.mode is None:
            return None
        sides = self.engine.sides_for_game(self.engine.game_no)
        return self._memory_call(
            "begin_game",
            self.engine.game_no,
            sides=sides,
            actor_types=self._memory_actor_types(),
            actor_metadata=self._memory_actor_metadata(),
        )

    def _finalize_memory_before_replacement(self):
        if self.mode is None:
            return
        context = self._memory_context()
        if self.engine.state == STATE_MATCH_OVER:
            accepted = self._memory_call("accept_match")
            if accepted and context.get("match_id"):
                self.memory_pipeline.submit(context["match_id"])
        else:
            self._memory_call("abort_match", "match_restarted_before_finish")

    def _current_game_timers(self):
        timers = {
            g: dict(snap) for g, snap in self.game_timers.items()
        }
        timers[self.engine.game_no] = self.timer.snapshot()
        return timers

    def _ai_record_metadata(self):
        if self.mode == GameMode.HUMAN_VS_HUMAN:
            return None
        profile = self.competition_profile or {}
        base = self._unwrap_ai()
        return {
            "difficulty": self.ai_difficulty,
            "engine": str(profile.get("ai_engine", "hybrid")),
            "ai_name": self.last_ai_name or str(getattr(base, "name", "") or ""),
            "using_native": bool(getattr(base, "using_native", False)),
            "neural_model_sha256": str(profile.get("neural_model_sha256", "") or ""),
            "search_time_limit_ms": profile.get("search_time_limit_ms"),
        }

    def _record_signature(self):
        return (
            self.engine.state,
            self.engine.game_no,
            tuple(
                (m["game"], m["no"], m["color"], m["q"], m["r"])
                for m in self.engine.history
            ),
            tuple(
                (r["game"], r["winner_color"], r.get("reason", ""))
                for r in self.engine.results
            ),
        )

    def advance_match(self):
        if self.engine.state != STATE_GAME_OVER:
            return
        # 切换下一局前保存刚结束这一局的计时快照，避免第 1 局用时丢失
        finished_game_no = self.engine.game_no
        self.timer.stop()
        self.game_timers[finished_game_no] = self.timer.snapshot()
        self.engine.next_game()
        if self.engine.state == STATE_MATCH_OVER:
            # 终局进入总结算时保留第 2 局计时、最后落子与 AI 候选分析，避免报告用时归零或统计缺失
            self._stop_pondering()
            self._cancel_ai_worker()
            self._invalidate_analysis(hide=True)
            self._sync_engine()
            self.overlay_dismissed = False
            self.state = S_MATCH_END
            return
        self._reset_transient_state()
        self._sync_engine()
        self.timer.reset()
        self._start_memory_game()
        self.timer.start(self.engine.current_color)
        self.state = S_PLAY

    # ---------- records and replay ----------

    def save_record(self):
        try:
            sig = self._record_signature()
            if (sig == self._last_saved_signature
                    and self.last_record_path is not None
                    and self.last_record_path.exists()):
                self.panel_message = f"记录无变化，沿用：{self.last_record_path.name}"
                return
            self.last_record_path = save_match_record(
                self.engine,
                self.mode,
                self._player_labels(),
                self.timer,
                game_timers=self._current_game_timers(),
                ai_metadata=self._ai_record_metadata(),
            )
            self._last_saved_signature = sig
            if self.engine.state == STATE_MATCH_OVER:
                document = load_record(self.last_record_path)
                context = self._memory_context()
                accepted = self._memory_call(
                    "accept_match",
                    record_id=document.get("record_id"),
                )
                if accepted and context.get("match_id"):
                    self.memory_pipeline.submit(context["match_id"])
            self.panel_message = f"记录已保存：{self.last_record_path.name}"
        except Exception as exc:
            self.panel_message = f"保存失败：{exc}"

    def start_replay(self, prefer_live=True):
        """启动复盘：当前对局已有落子时优先直接从内存复盘本场，否则读取最新 JSON 记录。"""
        document = None
        source_path = None
        if prefer_live and self.mode is not None and self.engine.history:
            try:
                document = build_match_record(
                    self.engine,
                    self.mode,
                    self._player_labels(),
                    self.timer,
                    game_timers=self._current_game_timers(),
                    ai_metadata=self._ai_record_metadata(),
                )
            except Exception as exc:
                self.panel_message = f"本场复盘构建失败：{exc}"
                return False
        else:
            source_path = latest_record() or self.last_record_path
            if source_path is None:
                self.panel_message = "暂无 JSON 对局记录"
                return False
            try:
                document = load_record(source_path)
            except RecordValidationError as exc:
                self.panel_message = f"记录异常：{exc}"
                return False
            except Exception as exc:
                self.panel_message = f"复盘失败：{exc}"
                return False
        try:
            self.replay = ReplaySession(document)
            self._cancel_ai_worker()
            self._invalidate_analysis(hide=True)
            self.replay_return_state = self.state
            self.timer.pause()
            self.state = S_REPLAY
            self.panel_message = (
                f"本场复盘（共 {len(self.replay.available_games)} 局）"
                if source_path is None else self.replay.record_status
            )
            if source_path is not None:
                self.last_record_path = source_path
            return True
        except RecordValidationError as exc:
            self.panel_message = f"记录异常：{exc}"
        except Exception as exc:
            self.panel_message = f"复盘失败：{exc}"
        return False

    def exit_replay(self):
        previous = self.replay_return_state
        self.replay = None
        self.state = previous
        if previous == S_PLAY:
            self.timer.resume()

    def replay_next(self):
        if self.replay is not None:
            self.replay.next()

    def replay_previous(self):
        if self.replay is not None:
            self.replay.previous()

    def replay_switch_game(self, game_no=None):
        if self.replay is None:
            return False
        games = self.replay.available_games
        if not games:
            return False
        if game_no is None:
            if len(games) <= 1:
                return False
            idx = games.index(self.replay.game_no)
            target = games[(idx + 1) % len(games)]
        else:
            if game_no not in games:
                return False
            target = game_no
        self.replay.switch_game(target)
        self.panel_message = f"已切换至第 {self.replay.game_no} 局复盘"
        return True

    def replay_switch_record(self, delta=1):
        """在复盘模式下切换 artifacts/records/ 中的历史 JSON 存档（[ / ] 或 PgUp / PgDn）。"""
        if self.state != S_REPLAY:
            return False
        files = list_records()
        if not files:
            self.panel_message = "暂无其他历史 JSON 存档"
            return False
        if self.last_record_path in files:
            idx = (files.index(self.last_record_path) + int(delta)) % len(files)
        else:
            idx = 0
        target = files[idx]
        try:
            document = load_record(target)
            self.replay = ReplaySession(document)
            self.last_record_path = target
            self.panel_message = f"存档 {idx + 1}/{len(files)}：{target.name}"
            self.sound.play("tick")
            return True
        except Exception as exc:
            self.panel_message = f"切换存档失败：{exc}"
            return False

    def request_ai_move_now(self):
        """AI 深搜期间请求提前停止并立即落子（M 键）。"""
        if (self.state == S_PLAY and not self.is_human_turn()
                and self.ai_worker is not None and self.ai_worker.is_alive()):
            self.ai_worker.request_move_now()
            self.panel_message = "已请求 AI 立即采用当前最佳着法落子…"
            self.sound.play("tick")
            return True
        return False

    # ---------- 输入 ----------
    def export_report(self):
        search_stats = self.last_search_stats or self._last_nonempty_search_stats
        if self.ai_worker is not None:
            search_stats = tuple(self.ai_worker.progress.get("candidates", ())) or search_stats
        try:
            self.last_report_paths = export_report_bundle(
                self.engine,
                self.mode,
                self._player_labels(),
                timer=self.timer,
                screen=self.screen,
                search_stats=search_stats,
                game_timers=self._current_game_timers(),
                ai_metadata=self._ai_record_metadata(),
            )
            self.match_report_dir = self.last_report_paths["directory"]
            self.panel_message = f"报告已导出：{self.match_report_dir.name}"
        except Exception as exc:
            self.panel_message = f"报告导出失败：{exc}"

    def open_report_dir(self):
        target = self.match_report_dir
        if target is None and self.last_report_paths:
            target = self.last_report_paths.get("directory")
        if target is None or not os.path.isdir(str(target)):
            self.panel_message = "暂无可打开的报告目录"
            return False
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(target))
            self.panel_message = f"已打开报告目录：{target.name}"
            return True
        except Exception as exc:
            self.panel_message = f"打开目录失败：{exc}"
            return False

    def save_screenshot(self):
        try:
            path = capture_screen(self.screen)
            self.panel_message = f"截图已保存：{path.name}"
        except Exception as exc:
            self.panel_message = f"截图失败：{exc}"

    def pick(self, pos):
        q, r = pixel_to_hex(*pos)
        return (q, r) if self.board.in_range(q, r) else None
    def _handle_panel_click(self, pos):
        if self.state == S_START:
            return False
        if self.history_panel.undo_button.collidepoint(pos):
            if self.state != S_REPLAY:
                self.undo_move()
            return True
        if self.history_panel.save_button.collidepoint(pos):
            if self.state != S_REPLAY:
                self.save_record()
            return True
        if self.history_panel.export_button.collidepoint(pos):
            if self.state != S_REPLAY:
                self.export_report()
            return True
        if self.history_panel.replay_button.collidepoint(pos):
            if self.state == S_REPLAY:
                self.exit_replay()
            else:
                self.start_replay()
            return True
        if self.history_panel.analysis_button.collidepoint(pos):
            if self.state != S_REPLAY:
                self.start_analysis()
            return True
        if self.state == S_REPLAY and self.replay is not None:
            target = self.history_panel.history_click_target(pos)
            if target is not None:
                kind, value = target
                if kind == "start":
                    self.replay.goto(0)
                elif kind == "end":
                    self.replay.goto(self.replay.total_moves)
                else:
                    self.replay.goto(value)
                self.sound.play("tick")
                return True
        return False

    def on_click(self, pos):
        if self.analysis_panel.visible:
            action = self.analysis_panel.handle_click(pos)
            if action == "retry":
                self.start_analysis()
            elif action == "close":
                self.close_analysis()
            return
        if self._handle_panel_click(pos):
            return
        if self.state == S_PLAY:
            for rect, action in self.top_buttons:
                if rect.collidepoint(pos):
                    self._run_overlay_action(action)
                    return
        if self.state == S_START:
            for rect, diff_key in self.difficulty_buttons:
                if rect.collidepoint(pos):
                    self.set_ai_difficulty(diff_key)
                    return
            for rect, mode in self.mode_buttons:
                if rect.collidepoint(pos):
                    self.start_mode(mode)
                    return
        elif self.state == S_REPLAY:
            if pos[0] < BOARD_W:
                self.replay_next()
        elif self.state in (S_WIN, S_MATCH_END):
            self._handle_overlay_click(pos)
        elif self.state == S_PLAY:
            if not self.is_human_turn():
                return
            cell = self.pick(pos)
            if cell is None or not self.board.is_empty(*cell):
                return
            self.apply_move(*cell)

    def clear_coord_input(self):
        self.coord_input = ""
        self.coord_error = ""

    def preview_coord_cell(self):
        """将当前键盘输入缓冲按严格先纵后横（1A–11K）解析为 (q, r)，无效返回 None。"""
        if not self.coord_input:
            return None
        return parse_cell(self.coord_input.upper(), strict=True)

    def submit_coord_input(self):
        """提交键盘直输的落子坐标（严格先纵后横 1A–11K）。"""
        if self.state != S_PLAY or not self.is_human_turn():
            return False
        raw = self.coord_input.strip().upper()
        if not raw:
            return False
        cell = parse_cell(raw, strict=True)
        if cell is None:
            self.coord_error = f"{raw} 无效（需 1A–11K）"
            self.sound.play("tick")
            return False
        if not self.board.is_empty(*cell):
            self.coord_error = f"{cell_name(*cell)} 已有棋子"
            self.sound.play("tick")
            return False
        self.clear_coord_input()
        self.apply_move(*cell)
        return True

    def handle_coord_key(self, event):
        """在轮到手动落子时支持直接键入 1A–11K + Enter 录入坐标，不冲突全局快捷键。"""
        if self.state != S_PLAY or not self.is_human_turn():
            return False
        key = event.key
        if key == pygame.K_ESCAPE:
            if self.coord_input or self.coord_error:
                self.clear_coord_input()
                self.sound.play("tick")
                return True
            return False
        if key == pygame.K_BACKSPACE:
            if self.coord_input or self.coord_error:
                self.coord_input = self.coord_input[:-1]
                self.coord_error = ""
                return True
            return False
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if self.coord_input:
                self.submit_coord_input()
                return True
            return False

        # 数字 0-9（主键盘或小键盘）：随时开启/追加行号（1..11）
        digit = None
        if pygame.K_0 <= key <= pygame.K_9:
            digit = chr(ord("0") + (key - pygame.K_0))
        elif pygame.K_KP0 <= key <= pygame.K_KP9:
            digit = chr(ord("0") + (key - pygame.K_KP0))
        if digit is not None:
            if not self.coord_input and digit == "0":
                return True
            if (len(self.coord_input) < 2 and self.coord_input.isdigit()) or not self.coord_input:
                candidate = self.coord_input + digit
                if int(candidate) <= 11:
                    self.coord_input = candidate
                    self.coord_error = ""
            return True

        # 字母 A-K：已输入行号数字后追加列标；空输入时若非全局快捷键则友好提示“先输行号”
        if pygame.K_a <= key <= pygame.K_k:
            if self.coord_input and self.coord_input.isdigit():
                letter = chr(ord("A") + (key - pygame.K_a))
                self.coord_input = f"{self.coord_input}{letter}"
                self.coord_error = ""
                return True
            if not self.coord_input and key not in (pygame.K_c, pygame.K_h):
                self.coord_error = "请先输行号(1-11)再输列标，如 6F"
                self.sound.play("tick")
                return True
        return False

    def _handle_overlay_click(self, pos):
        """处理终局弹窗与顶部观盘条的显式按钮点击；点弹窗外空白仅收起弹窗不重置对局。"""
        for rect, action in self.overlay_buttons:
            if rect.collidepoint(pos):
                self._run_overlay_action(action)
                return
        if (not self.overlay_dismissed
                and pos[0] < BOARD_W
                and self.overlay_rect.width > 0
                and not self.overlay_rect.collidepoint(pos)):
            self.overlay_dismissed = True
            self.sound.play("tick")

    def _run_overlay_action(self, action):
        self.sound.play("click")
        if action == "advance":
            self.advance_match()
        elif action == "dismiss":
            self.overlay_dismissed = True
        elif action == "show_overlay":
            self.overlay_dismissed = False
        elif action == "replay":
            self.start_replay(prefer_live=True)
        elif action == "save":
            self.save_record()
        elif action == "export":
            self.export_report()
        elif action == "open_report_dir":
            self.open_report_dir()
        elif action == "rematch":
            self.reset_match(show_intro=False)
        elif action == "home":
            self.reset_match(show_intro=True)

    def on_space(self):
        if self.state == S_START:
            self.start_mode(GameMode.HUMAN_VS_HUMAN)
        elif self.state == S_REPLAY:
            self.replay_next()
        elif self.state == S_WIN:
            self.advance_match()
        elif self.state == S_MATCH_END:
            if self.overlay_dismissed:
                self.overlay_dismissed = False
        elif self.state == S_PLAY and self.mode == GameMode.AI_VS_AI:
            self.paused = not self.paused
            if self.paused:
                self.timer.pause()
            else:
                self.timer.resume()

    def undo_move(self):
        """Undo one move, or AI+human in human-vs-AI modes."""
        if self.state not in (S_PLAY, S_WIN, S_MATCH_END):
            self.panel_message = "当前状态不能悔棋"
            return False
        if not self.engine.can_undo():
            self.panel_message = "当前没有可以悔棋的棋子"
            return False

        self._stop_pondering()
        self._reset_ai_tree()
        self._cancel_ai_request()
        self.clear_coord_input()
        count = 1
        if self.mode != GameMode.HUMAN_VS_HUMAN:
            moves = self.engine.game_moves()
            if moves and not self.is_human_color(moves[-1]["color"]):
                if len(moves) == 1 and self.mode in (
                    GameMode.HUMAN_RED_VS_AI, GameMode.HUMAN_BLUE_VS_AI
                ):
                    self.panel_message = "AI 先手第 1 手不可单独悔棋，请直接应子或点重开"
                    return False
                count = min(2, len(moves))

        count = min(count, len(self.timer_history))
        if count <= 0:
            self.panel_message = "计时历史不可用，无法悔棋"
            return False

        was_match_end = (self.state == S_MATCH_END)
        restore_index = len(self.timer_history) - count
        timer_snapshot = self.timer_history[restore_index]
        undone = self.engine.undo_move(count)
        if undone <= 0:
            self.panel_message = "悔棋失败"
            return False
        self._memory_call("undo_moves", undone)
        self._pending_memory_trace = None
        self._invalidate_analysis(mark_stale=True)

        del self.timer_history[-undone:]
        self.timer.restore(timer_snapshot)
        now = pygame.time.get_ticks()
        self._sync_engine()
        self.state = S_PLAY
        self.overlay_dismissed = False
        if was_match_end:
            self.game_timers.pop(self.engine.game_no, None)
            self.match_report_dir = None
            self._last_saved_signature = None
        self.last_ownership = None
        self.last_pv = ()
        self.last_pv_start_color = None
        self.eval_red_prob = None
        self.win_at = None
        self.confetti = None
        self.last_move_at = now
        self.ripples = []
        self.paused = False
        self.timer.stop()
        self.timer.start(self.engine.current_color)
        self.panel_message = f"已悔棋 {undone} 步"
        self.sound.play("click")
        return True

    def apply_move(self, q, r, reason=None, elapsed_ms=None):
        self._stop_pondering()
        if self.engine.state != STATE_PLAYING:
            return False
        color = self.engine.current_color
        board_before = snapshot_board(self.board)
        trace = self._pending_memory_trace
        if (trace is None or trace.color != color or trace.move != (q, r)):
            if self.is_human_color(color):
                trace = human_decision_trace(
                    (q, r), color, reason, self.player_of(color)
                )
            else:
                trace = None
        if elapsed_ms is not None:
            move_ms = max(0.0, float(elapsed_ms))
        elif (self.timer.active_color == color
              and self.timer.active_since is not None):
            move_ms = max(
                0.0, (self.timer._clock() - self.timer.active_since) * 1000.0
            )
        else:
            move_ms = 0.0
        timer_snapshot = self.timer.savepoint()
        try:
            won = self.engine.play_move(q, r, ms=move_ms, reason=reason)
        except IllegalMoveError:
            self._pending_memory_trace = None
            return False
        self._pending_memory_trace = None
        if trace is not None:
            self._memory_call("record_move", board_before, trace)
        self.timer_history.append(timer_snapshot)
        self.clear_coord_input()
        self._invalidate_analysis(mark_stale=True)
        # 同步推进或清空 V 键主变预演：命中 PV[0] 则前进一步并翻转颜色，偏离则清空
        if self.last_pv:
            if (q, r) == self.last_pv[0]:
                self.last_pv = self.last_pv[1:]
                self.last_pv_start_color = BLUE if color == RED else RED
            else:
                self.last_pv = ()
                self.last_pv_start_color = None
        now = pygame.time.get_ticks()
        self.last_move = (q, r, color, reason)
        self.last_move_at = now
        if (self.mode in (GameMode.HUMAN_RED_VS_AI, GameMode.HUMAN_BLUE_VS_AI)
                and not self.is_human_color(color)):
            self.last_ai_move = (q, r, color, reason or "", move_ms)
            move_no = len(self.engine.game_moves())
            print(
                f"[AI落子] 第{self.engine.game_no}局 第{move_no}手 "
                f"{CNAMES[color]} -> {cell_name(q, r)} "
                f"(第{r + 1}行第{chr(65 + q)}列) | 耗时 {move_ms:.1f}ms"
                + (f" | {reason}" if reason else ""),
                flush=True,
            )
        self.ripples.append((q, r, color, now))
        self.ripples = self.ripples[-12:]
        self.sound.play("tap")
        self._sync_engine()
        if won or self.engine.state == STATE_GAME_OVER:
            result_reason = (
                self.engine.results[-1].get("reason", "connect")
                if self.engine.results else "connect"
            )
            self._memory_call(
                "mark_game_over",
                self.engine.winner_color,
                result_reason,
            )
            self.timer.stop()
            self.state = S_WIN
            self.overlay_dismissed = False
            self.win_at = now
            self.confetti = make_confetti(self.renderer)
            self.sound.play("win")
            self.pending_move = None
            self.pending_reason = None
            self.ai_worker = None
        else:
            self.timer.switch_to(self.engine.current_color)
            self.state = S_PLAY
        return won

    # ---------- AI ----------
    def _consume_ai_result(self, result):
        if result is None:
            return
        if (result.request_id != self.ai_request_id or self.state != S_PLAY
                or self.engine.current_color != result.color
                or result.cancelled):
            return
        if result.ai is not None:
            if self.mode == GameMode.AI_VS_AI:
                pid = self.player_of(result.color)
                self._ais[pid] = result.ai
            self.ai = result.ai
        if result.competition_profile:
            self.competition_profile = dict(result.competition_profile)
            self.competition_profile_error = ""
        self.last_ai_name = str(result.ai_name or "")
        warning = result.configuration_warning or result.init_error or ""
        if result.init_error:
            print(f"[AI] {result.init_error}")
        if result.inference_error:
            print(f"[AI] {result.inference_error}")
            fallback_warning = "模型推理失败，已回退基础 AI"
            warning = f"{warning}; {fallback_warning}" if warning else fallback_warning
        self.competition_profile_warning = warning
        stats = tuple(result.search_stats or ())
        self.last_search_stats = stats
        if stats:
            self._last_nonempty_search_stats = stats
        self.last_ai_explanation = result.explanation
        inner_ai = self._unwrap_ai(result.ai) if result.ai is not None else self._unwrap_ai()
        own = getattr(inner_ai, "last_ownership", None) if inner_ai is not None else None
        if own is not None:
            self.last_ownership = own
        exp_meta = (
            dict(result.explanation.get("metadata") or {})
            if isinstance(result.explanation, dict) else {}
        )
        pv_raw = exp_meta.get("pv") or ()
        # Keep full PV starting at result.move; apply_move() will advance pv[0] once placed
        self.last_pv = tuple(tuple(m) for m in pv_raw[:7] if isinstance(m, (list, tuple)) and len(m) == 2)
        self.last_pv_start_color = result.color
        wr = exp_meta.get("root_win_rate")
        if wr is not None:
            wr_f = max(0.0, min(1.0, float(wr)))
            self.eval_red_prob = wr_f if result.color == RED else (1.0 - wr_f)
        if result.fallback_error:
            print(f"[AI] {result.fallback_error}")
            self.ai_status_message = "AI 执行失败"
            self._pending_memory_trace = None
            return
        if result.move is None:
            self._pending_memory_trace = None
            return
        self.pending_move = result.move
        self.pending_reason = result.reason
        self.pending_elapsed_ms = float(result.elapsed_ms or 0.0)
        try:
            self._pending_memory_trace = ai_decision_trace(result)
        except Exception as exc:
            self._pending_memory_trace = None
            print(f"[MEMORY] 决策轨迹创建失败: {exc}")
        delay_ms = (
            AI_DELAY_MS
            if self.mode == GameMode.AI_VS_AI else
            HUMAN_VS_AI_DELAY_MS
        )
        self.ai_act_at = pygame.time.get_ticks() + delay_ms

    def _ai_progress_text(self):
        if self.ai_worker is None:
            return ""
        progress = self.ai_worker.progress
        phase = progress.get("phase")
        if phase == "loading":
            return "AI 正在加载模型…"
        if phase == "searching":
            best = progress.get("best_move")
            best_text = cell_name(*best) if best else "-"
            return (
                f"搜索 {progress.get('completed', 0)}/"
                f"{progress.get('total', 0)}\n"
                f"最佳 {best_text} · {progress.get('elapsed_ms', 0):.0f} ms"
            )
        if phase == "thinking":
            return "AI 正在思考…"
        return ""

    def update_ai(self):
        if self.state != S_PLAY or self.is_human_turn():
            return
        self._prune_retired_workers()
        if self._retired_workers:
            return
        now = pygame.time.get_ticks()
        if self.pending_move is not None:
            if now >= self.ai_act_at:
                q, r = self.pending_move
                reason = self.pending_reason
                elapsed_ms = self.pending_elapsed_ms
                self.pending_move = None
                self.pending_elapsed_ms = 0.0
                self.apply_move(q, r, reason, elapsed_ms=elapsed_ms)
            return
        if self.ai_worker is not None:
            if self.ai_worker.is_alive():
                return
            worker, self.ai_worker = self.ai_worker, None
            if worker.result is not None:
                self._consume_ai_result(worker.result)
                return
        color = self.engine.current_color
        is_spectate = self.mode == GameMode.AI_VS_AI
        pid = self.player_of(color) if is_spectate else 1
        slot_ai = self._ais.get(pid) if is_spectate else self.ai
        self.ai_request_id += 1
        self.ai_worker = AIWorker(
            self.board,
            color,
            self.ai_request_id,
            ai=slot_ai,
            ai_loader=self._make_ai_loader(player_id=pid),
            memory_context=self._memory_context(),
        )
        self.ai_worker.start()

    def quit(self):
        self._stop_pondering()
        self._finalize_memory_before_replacement()
        self._memory_call("flush", timeout=3.0)
        self._memory_call("close")
        self.memory_pipeline.close(timeout=3.0)
        self._cancel_analysis_worker(timeout=1.0)
        for worker in self._retired_analysis_workers:
            worker.cancel()
            worker.join(0.2)
        self._retired_analysis_workers = [
            worker for worker in self._retired_analysis_workers
            if worker.is_alive()
        ]
        self._cancel_ai_worker(timeout=1.0)
        for worker in self._retired_workers:
            worker.cancel()
            worker.join(0.2)
        self._retired_workers = [
            worker for worker in self._retired_workers if worker.is_alive()
        ]
        self._close_ais()
        self.sound.quit()
        pygame.quit()
        raise SystemExit

    def run(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.quit()
                if event.type == pygame.KEYDOWN:
                    ctrl = bool(pygame.key.get_mods() & pygame.KMOD_CTRL)
                    if event.key == pygame.K_F6:
                        self.toggle_analysis()
                        continue
                    if self.analysis_panel.visible:
                        if event.key == pygame.K_ESCAPE:
                            self.close_analysis()
                        continue
                    if not ctrl and self.handle_coord_key(event):
                        continue
                    if event.key == pygame.K_ESCAPE:
                        if self.state == S_REPLAY:
                            self.exit_replay()
                        elif self.state in (S_WIN, S_MATCH_END):
                            self.overlay_dismissed = not self.overlay_dismissed
                        elif self.state == S_START:
                            self.quit()
                    elif ctrl and event.key == pygame.K_z:
                        self.undo_move()
                    elif ctrl and event.key == pygame.K_s:
                        self.save_record()
                    elif ctrl and event.key == pygame.K_e:
                        self.export_report()
                    elif ctrl and event.key == pygame.K_p:
                        self.save_screenshot()
                    elif event.key == pygame.K_F5:
                        self.start_replay()
                    elif event.key == pygame.K_c and not ctrl:
                        self.colorblind = not self.colorblind
                        self.renderer.set_colorblind(self.colorblind)
                        self.history_panel.set_palette(self.renderer.CC)
                        self.sound.play("tick")
                        self.panel_message = (
                            "色盲友好配色已开启"
                            if self.colorblind else
                            "已恢复普通配色"
                        )
                    elif event.key == pygame.K_h and not ctrl:
                        self.show_ownership = not self.show_ownership
                        self.sound.play("tick")
                        if self.show_ownership and self.last_ownership is None:
                            self.panel_message = "领地热图已开启（AI 落子后显示）"
                        elif self.show_ownership:
                            self.panel_message = "领地热图已开启"
                        else:
                            self.panel_message = "领地热图已关闭"
                    elif event.key == pygame.K_n and not ctrl:
                        self.show_move_numbers = not self.show_move_numbers
                        self.sound.play("tick")
                        self.panel_message = (
                            "棋子手数编号已开启"
                            if self.show_move_numbers else
                            "棋子手数编号已关闭"
                        )
                    elif event.key == pygame.K_v and not ctrl:
                        self.show_pv_overlay = not self.show_pv_overlay
                        self.sound.play("tick")
                        self.panel_message = (
                            "AI 主变预演已开启"
                            if self.show_pv_overlay else
                            "AI 主变预演已关闭"
                        )
                    elif event.key == pygame.K_m and not ctrl:
                        self.request_ai_move_now()
                    elif self.state == S_REPLAY:
                        if event.key == pygame.K_LEFT:
                            self.replay_previous()
                        elif event.key in (pygame.K_RIGHT, pygame.K_SPACE):
                            self.replay_next()
                        elif event.key == pygame.K_HOME and self.replay is not None:
                            self.replay.goto(0)
                        elif event.key == pygame.K_END and self.replay is not None:
                            self.replay.goto(self.replay.total_moves)
                        elif event.key in (pygame.K_LEFTBRACKET, pygame.K_PAGEUP):
                            self.replay_switch_record(-1)
                        elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_PAGEDOWN):
                            self.replay_switch_record(1)
                        elif event.key == pygame.K_TAB:
                            self.replay_switch_game()
                        elif event.key in (pygame.K_1, pygame.K_2):
                            self.replay_switch_game(event.key - pygame.K_1 + 1)
                    elif event.key == pygame.K_SPACE:
                        self.on_space()
                    elif self.state == S_START and pygame.K_1 <= event.key <= pygame.K_4:
                        self.start_mode(event.key - pygame.K_1 + 1)
                elif event.type == pygame.VIDEORESIZE:
                    self._resize_window(event.w, event.h)
                elif event.type == pygame.MOUSEWHEEL and self.state != S_START:
                    self.history_panel.handle_scroll(
                        self._to_canvas(pygame.mouse.get_pos()), event.y
                    )
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.on_click(self._to_canvas(event.pos))
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    if self.state == S_REPLAY:
                        self.replay_previous()
                    elif self.state == S_PLAY and (self.coord_input or self.coord_error):
                        self.clear_coord_input()
                        self.sound.play("tick")
            self.hover = self.pick(self._to_canvas(pygame.mouse.get_pos()))
            if self.state == S_PLAY and not self.paused:
                self.update_ai()
                self.update_ponder()
            elif (self.state == S_WIN and self.mode == GameMode.AI_VS_AI
                  and not self.paused and self.win_at
                  and pygame.time.get_ticks() - self.win_at > WATCH_AUTO_MS):
                self.advance_match()
            self.update_analysis()
            self.draw()
            self._present()
            self.clock.tick(60)

    # ---------- 绘制 ----------
    def blit(self, text, pos, font, color, anchor="topleft"):
        surface = font.render(text, True, color)
        rect = surface.get_rect(**{anchor: pos})
        self.screen.blit(surface, rect)
        return rect

    def draw(self):
        self.screen.fill(theme.INK_TOP)
        replaying = self.state == S_REPLAY and self.replay is not None
        board = self.replay.board if replaying else self.board
        win_path = self.replay.win_path if replaying else self.win_path
        last_move = self.replay.last_move if replaying else self.last_move
        now = pygame.time.get_ticks()
        can_hover = self.state == S_PLAY and self.is_human_turn()
        preview_color = self.engine.current_color if can_hover else None
        self.ripples = [
            event for event in self.ripples if now - event[3] <= 700
        ]
        move_numbers = {
            (q, r): idx for idx, (q, r, _) in enumerate(board.history, 1)
        }
        pv_moves = (
            self.last_pv
            if (self.show_pv_overlay and not replaying and self.state == S_PLAY)
            else None
        )
        live_eval_red = None if replaying else self.eval_red_prob
        if (not replaying and self.ai_worker is not None and self.ai_worker.is_alive()):
            prog_cands = self.ai_worker.progress.get("candidates")
            if prog_cands:
                top_val = prog_cands[0].get("score")
                if top_val is None:
                    top_val = prog_cands[0].get("value")
                if top_val is not None:
                    v_f = max(0.0, min(1.0, float(top_val)))
                    live_eval_red = v_f if self.ai_worker.color == RED else (1.0 - v_f)
        self.renderer.draw(
            self.screen,
            board,
            hover=self.hover,
            preview_color=preview_color,
            win_path=win_path,
            last_move=last_move,
            can_hover=can_hover,
            now_ms=now,
            last_move_at=None if replaying else self.last_move_at,
            win_started_at=None if replaying else self.win_at,
            ripples=() if replaying else tuple(self.ripples),
            target_cell=self.preview_coord_cell() if can_hover else None,
            ownership=(
                self.last_ownership
                if (self.show_ownership and not replaying)
                else None
            ),
            show_numbers=self.show_move_numbers,
            move_numbers=move_numbers,
            pv_moves=pv_moves,
            pv_start_color=self.last_pv_start_color,
            eval_red_prob=live_eval_red,
        )
        if self.state != S_START:
            moves = (
                self.replay.moves
                if replaying
                else self.engine.game_moves(self.game_no)
            )
            game_no = self.replay.game_no if replaying else self.game_no
            status = self._panel_status()
            ai_thinking = (
                not replaying
                and self.ai_worker is not None
                and self.ai_worker.is_alive()
            )
            if replaying:
                search_stats = ()
                ai_explanation = None
                if self.replay.step > 0 and self.replay.step <= len(self.replay.moves):
                    rm = self.replay.moves[self.replay.step - 1]
                    ai_explanation = {
                        "step_no": self.replay.step,
                        "side_label": CNAMES.get(rm.get("color"), ""),
                        "selected_move": (rm.get("q"), rm.get("r")),
                        "tactic": rm.get("reason", ""),
                        "elapsed_ms": rm.get("ms"),
                    }
                doc = self.replay.document
                gt = (doc.get("game_timers_seconds") or {}).get(str(game_no))
                raw_t = gt if isinstance(gt, dict) else (doc.get("timers_seconds") or {})
                timers_display = {
                    RED: format_seconds(raw_t.get(str(RED), raw_t.get(RED, 0))),
                    BLUE: format_seconds(raw_t.get(str(BLUE), raw_t.get(BLUE, 0))),
                }
            else:
                ai_explanation = self.last_ai_explanation
                timers_display = self.timer.formatted()
                if self.ai_worker is not None:
                    search_stats = tuple(self.ai_worker.progress.get("candidates", ()))
                else:
                    search_stats = self.last_search_stats
            self.history_panel.draw(
                self.screen,
                moves,
                game_no,
                timers=timers_display,
                ai_status=status,
                replay_mode=replaying,
                search_stats=search_stats,
                ai_explanation=ai_explanation,
                undo_enabled=(
                    not replaying
                    and self.state in (S_PLAY, S_WIN, S_MATCH_END)
                    and self.engine.can_undo()
                ),
                analysis_active=self.analysis_status == "loading",
                analysis_available=self.analysis_configured,
                active_color=(
                    None if replaying or self.state != S_PLAY
                    else self.engine.current_color
                ),
                mouse_pos=self._to_canvas(pygame.mouse.get_pos()),
                active_step=self.replay.step if replaying else None,
                ai_thinking=ai_thinking,
            )
        self.draw_hud()
        if self.state == S_START:
            self.draw_start_screen()
        elif self.state == S_WIN:
            self.draw_win_banner()
        elif self.state == S_MATCH_END:
            self.draw_match_end()
        elif self.state == S_REPLAY:
            self.draw_replay_banner()
        if self.analysis_panel.visible:
            self.analysis_panel.draw(
                self.screen,
                status=self.analysis_status,
                analysis=self.last_analysis,
                error=self.analysis_error,
                model_name=self.analysis_model,
                elapsed_ms=self.analysis_elapsed_ms,
                position_id=self.analysis_position_id,
            )

    def _competition_status_lines(self, dynamic=""):
        profile = self.competition_profile or {}
        if self.competition_profile_error:
            return [
                "AI 配置异常",
                self.competition_profile_error,
                "检查 competition_profile.json",
                dynamic or "已回退基础 AI",
            ]
        if not profile:
            return ["AI 配置未加载", "-", "-", dynamic]
        engine = str(profile.get("ai_engine", "-"))
        mode = str(profile.get("memory_mode", "-"))
        profile_name = str(profile.get("profile_name", "-"))
        model_hash = str(profile.get("neural_model_sha256", "") or "")[:8] or "-"
        search_ms = int(float(profile.get("search_time_limit_ms", 0) or 0))
        hard_ms = int(float(profile.get("hard_move_limit_ms", 0) or 0))
        ai_name = self.last_ai_name or engine
        exp_meta = {}
        if isinstance(self.last_ai_explanation, dict):
            exp_meta = dict(self.last_ai_explanation.get("metadata") or {})
        prior_tag = exp_meta.get("prior_backend")
        if not prior_tag:
            inner = self._unwrap_ai()
            prior_tag = getattr(inner, "_active_prior_backend", None)
        threads_tag = exp_meta.get("threads_used")
        nps_tag = exp_meta.get("nps")
        if isinstance(prior_tag, str) and prior_tag.startswith("rtx5060-"):
            nps_txt = f" · {int(nps_tag)/1000:.1f}k/s" if nps_tag else ""
            model_line = f"RTX5060 GPU-PUCT{nps_txt} · H-Search"
        elif prior_tag == "v6-onnx":
            model_line = f"HexNetV6 ONNX · {threads_tag or 12}t Shared-Tree"
        else:
            model_line = f"mem {mode} · model {model_hash}"
        detail = str(dynamic or "").replace("\n", " · ")
        warning = str(self.competition_profile_warning or "").strip()
        if warning:
            detail = f"{warning} · {detail}" if detail else warning
        return [
            f"AI {ai_name} · {engine}",
            profile_name,
            model_line,
            f"S {search_ms} / H {hard_ms} ms" + (f" · {detail}" if detail else ""),
        ]
    def _panel_status(self):
        if self.state == S_REPLAY and self.replay is not None:
            hint = "← → 步进 / Tab 切局 / Esc 返回" if len(self.replay.available_games) > 1 else "← → 切换 / Esc 返回"
            return (
                f"复盘 {self.replay.step}/{self.replay.total_moves}\n"
                f"{self.replay.record_status} / {self.replay.game_no} 局\n"
                f"{hint}"
            )
        progress = self._ai_progress_text()
        ponder_text = ""
        if self._ponder_thread is not None and self._ponder_thread.is_alive():
            target = self._unwrap_ai()
            iters = int(getattr(target, "last_ponder_iterations", 0) or 0)
            if iters > 0:
                ponder_text = f"预思考 {iters}次"
        parts = [
            part for part in (
                self.ai_status_message, progress, ponder_text, self.panel_message
            ) if part
        ]
        return "\n".join(self._competition_status_lines(" · ".join(parts)))

    def draw_hud(self):
        self.overlay.draw_hud()

    def draw_start_screen(self):
        self.overlay.draw_start_screen()

    def draw_win_banner(self):
        self.overlay.draw_win_banner()

    def draw_match_end(self):
        self.overlay.draw_match_end()

    def draw_replay_banner(self):
        self.overlay.draw_replay_banner()


def main():
    HexGame().run()


if __name__ == "__main__":
    main()
