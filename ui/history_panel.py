# -*- coding: utf-8 -*-
"""右侧暖砂控制台：双计时卡、操作工具栏、可滚落子记录、AI 候选条形图与引擎状态。"""
import pygame

from hex_board import BLUE, RED, cell_name
from ui import theme
from ui.board_renderer import BOARD_W, WINDOW_H


PANEL_W = 360
PANEL_BG = theme.SIDE_BG
PANEL_LINE = theme.SIDE_LINE
ROW_ALT = theme.SIDE_ALT
BUTTON_BG = theme.SIDE_BUTTON
BUTTON_HOVER = theme.SIDE_BUTTON_HOVER
PLAYER_NAMES = {RED: "红", BLUE: "蓝"}


class HistoryPanel:
    """五段式独立卡片控制台，严格分区防止任何文字重叠或溢出。"""

    def __init__(self):
        self.title_font = None
        self.body_font = None
        self.small_font = None
        self.red_color = theme.RED_CLR
        self.blue_color = theme.BLUE_CLR

        left_x = BOARD_W + 16
        right_x = BOARD_W + 186
        btn_w, btn_h = 158, 40
        full_w = PANEL_W - 32
        self.undo_button = pygame.Rect(left_x, 96, btn_w, btn_h)
        self.save_button = pygame.Rect(right_x, 96, btn_w, btn_h)
        self.export_button = pygame.Rect(left_x, 144, btn_w, btn_h)
        self.replay_button = pygame.Rect(right_x, 144, btn_w, btn_h)
        self.analysis_button = pygame.Rect(left_x, 192, full_w, 44)

        self.history_card = pygame.Rect(BOARD_W + 16, 248, full_w, 222)
        self.ai_card = pygame.Rect(BOARD_W + 16, 480, full_w, 162)
        self.status_card = pygame.Rect(BOARD_W + 16, 654, full_w, 92)

        self._scroll_offset = 0
        self._last_move_count = 0
        self._last_active_step = None
        self.history_row_rects = []
        self.replay_start_button = pygame.Rect(0, 0, 0, 0)
        self.replay_end_button = pygame.Rect(0, 0, 0, 0)

    def history_click_target(self, pos):
        """在复盘模式下点击记录行或首尾按钮，返回 ('goto', step) 或 None。"""
        if self.replay_start_button.width > 0 and self.replay_start_button.collidepoint(pos):
            return ("start", 0)
        if self.replay_end_button.width > 0 and self.replay_end_button.collidepoint(pos):
            return ("end", -1)
        for rect, step_no in self.history_row_rects:
            if rect.collidepoint(pos):
                return ("goto", step_no)
        return None

    def set_fonts(self, title_font, body_font, small_font=None):
        self.title_font = title_font
        self.body_font = body_font
        self.small_font = small_font or body_font

    def set_palette(self, main_colors):
        """同步色盲模式的双方主色。"""
        self.red_color = main_colors.get(RED, theme.RED_CLR)
        self.blue_color = main_colors.get(BLUE, theme.BLUE_CLR)

    def handle_scroll(self, pos, delta):
        """在落子记录卡内支持鼠标滚轮上下翻阅历史手数。"""
        if not self.history_card.collidepoint(pos):
            return False
        self._scroll_offset = max(0, self._scroll_offset + int(delta))
        return True

    def draw(self, screen, moves, game_no, timers=None, ai_status="",
             replay_enabled=True, replay_mode=False, search_stats=None,
             ai_explanation=None, undo_enabled=False,
             analysis_active=False, analysis_available=True,
             active_color=None, mouse_pos=None, active_step=None,
             ai_thinking=False):
        pygame.draw.rect(screen, PANEL_BG, (BOARD_W, 0, PANEL_W, WINDOW_H))
        pygame.draw.line(screen, PANEL_LINE, (BOARD_W, 0), (BOARD_W, WINDOW_H), 2)

        hover_pos = mouse_pos if mouse_pos is not None else pygame.mouse.get_pos()

        # 卡片 1：双计时器（y = 14..84）
        self._draw_timers(screen, timers or {}, active_color=active_color)

        # 卡片 2：2x2 主操作 + 全宽 AI 棋局分析主按钮（y = 96..236）
        self._draw_buttons(
            screen,
            replay_enabled,
            replay_mode,
            undo_enabled=undo_enabled,
            analysis_active=analysis_active,
            analysis_available=analysis_available,
            mouse=hover_pos,
        )

        # 卡片 3：落子记录（y = 248..470，展示 8 行）
        self._draw_history_card(
            screen, moves, game_no, replay_mode=replay_mode, active_step=active_step
        )

        # 卡片 4：AI 决策分析 / MCTS 候选条形图（y = 480..642）
        self._draw_ai_card(
            screen, ai_explanation, search_stats,
            ai_thinking=ai_thinking, replay_mode=replay_mode,
        )

        # 卡片 5：引擎与系统状态（y = 654..746）
        self._draw_status_card(screen, ai_status)

    def _draw_card_frame(self, screen, rect, border_color=None):
        theme.rrect(screen, rect, theme.SIDE_CARD, 12)
        pygame.draw.rect(
            screen,
            border_color or theme.SIDE_LINE,
            rect,
            1,
            border_radius=12,
        )

    def _draw_timers(self, screen, timers, active_color=None):
        red = timers.get(RED, "00:00")
        blue = timers.get(BLUE, "00:00")
        cards = (
            (pygame.Rect(BOARD_W + 16, 14, 158, 70), RED, self.red_color, red),
            (pygame.Rect(BOARD_W + 186, 14, 158, 70), BLUE, self.blue_color, blue),
        )
        for rect, color, accent, value in cards:
            is_active = active_color == color
            fill = theme.PANEL_HI if is_active else theme.SIDE_CARD
            theme.rrect(screen, rect, fill, 12)
            pygame.draw.rect(
                screen,
                accent if is_active else theme.SIDE_LINE,
                rect,
                2 if is_active else 1,
                border_radius=12,
            )
            # 顶部微色条
            pygame.draw.rect(
                screen, accent, (rect.x + 12, rect.y + 8, 28, 4), border_radius=2
            )
            pygame.draw.circle(screen, accent, (rect.x + 18, rect.y + 28), 5)
            self._text(
                screen,
                f"{PLAYER_NAMES[color]}方用时",
                (rect.x + 30, rect.y + 18),
                self.body_font,
                theme.DIM_CLR,
            )
            time_font = self.title_font or self.body_font
            self._text(
                screen,
                value,
                (rect.x + 16, rect.y + 40),
                time_font,
                theme.TEXT_CLR,
            )

    def _draw_buttons(self, screen, replay_enabled, replay_mode,
                      undo_enabled=False, analysis_active=False,
                      analysis_available=True, mouse=(-1, -1)):
        buttons = (
            (self.undo_button, "悔棋", undo_enabled, False),
            (self.save_button, "保存记录", not replay_mode, False),
            (self.export_button, "导出报告", not replay_mode, False),
            (self.replay_button, "退出复盘" if replay_mode else "复盘",
             replay_enabled, replay_mode),
        )
        for rect, label, enabled, active in buttons:
            hovered = enabled and rect.collidepoint(mouse)
            if not enabled:
                fill = (232, 224, 211)
                border = (218, 206, 189)
                text_color = theme.FAINT_CLR
            elif active:
                fill = theme.SIDE_BUTTON_ACTIVE
                border = theme.GOLD_DEEP
                text_color = theme.TEXT_CLR
            elif hovered:
                fill = BUTTON_HOVER
                border = theme.GOLD_DEEP
                text_color = theme.TEXT_CLR
            else:
                fill = BUTTON_BG
                border = theme.SIDE_LINE
                text_color = theme.TEXT_CLR

            theme.rrect(screen, rect, fill, 9)
            pygame.draw.rect(screen, border, rect, 1, border_radius=9)
            if self.body_font is not None:
                surface = self.body_font.render(label, True, text_color)
                screen.blit(surface, surface.get_rect(center=rect.center))

        # 全宽主行动按钮：AI 棋局分析（F6）
        rect = self.analysis_button
        analysis_enabled = not replay_mode and analysis_available
        hovered = analysis_enabled and rect.collidepoint(mouse)
        if analysis_active:
            label = "大模型正在分析当前棋局…"
            fill = theme.GOLD_SOFT
            border = theme.GOLD_DEEP
            text_color = theme.GOLD_DEEP
        elif not analysis_enabled:
            label = "AI 棋局分析（复盘中不可用）" if replay_mode else "AI 棋局分析未启用"
            fill = (232, 224, 211)
            border = (218, 206, 189)
            text_color = theme.FAINT_CLR
        elif hovered:
            label = "AI 棋局分析  ·  F6"
            fill = theme.GOLD
            border = theme.GOLD_DEEP
            text_color = theme.WHITE
        else:
            label = "AI 棋局分析  ·  F6"
            fill = theme.GOLD_SOFT
            border = theme.GOLD_DEEP
            text_color = theme.TEXT_CLR

        theme.rrect(screen, rect, fill, 10)
        pygame.draw.rect(screen, border, rect, 1 if not hovered else 2, border_radius=10)
        if analysis_enabled and not analysis_active:
            dot_color = theme.WHITE if hovered else theme.GOLD_DEEP
            pygame.draw.circle(screen, dot_color, (rect.x + 22, rect.centery), 4)
        if self.body_font is not None:
            surface = self.body_font.render(label, True, text_color)
            screen.blit(surface, surface.get_rect(center=rect.center))

    def _draw_history_card(self, screen, moves, game_no, replay_mode=False,
                           active_step=None):
        rect = self.history_card
        self._draw_card_frame(screen, rect)
        self.history_row_rects = []
        self.replay_start_button = pygame.Rect(0, 0, 0, 0)
        self.replay_end_button = pygame.Rect(0, 0, 0, 0)
        moves_list = list(moves)
        total = len(moves_list)
        if total != self._last_move_count:
            self._scroll_offset = 0
            self._last_move_count = total

        visible = 8
        max_offset = max(0, total - visible)
        if replay_mode and active_step is not None:
            if active_step != self._last_active_step:
                self._last_active_step = active_step
                if active_step <= 0:
                    self._scroll_offset = max_offset
                else:
                    # Keep active_step (1-based) strictly inside [start + 1, end]
                    cur_end = total - self._scroll_offset
                    cur_start = max(0, cur_end - visible)
                    if active_step <= cur_start:
                        self._scroll_offset = max(0, min(max_offset, total - (active_step + visible - 1)))
                    elif active_step > cur_end:
                        self._scroll_offset = max(0, min(max_offset, total - active_step))
        else:
            self._last_active_step = None
        self._scroll_offset = max(0, min(self._scroll_offset, max_offset))

        end = total - self._scroll_offset
        start = max(0, end - visible)
        rows = moves_list[start:end]

        # 卡片标题栏
        pygame.draw.rect(
            screen, theme.GOLD, (rect.x + 12, rect.y + 11, 4, 15), border_radius=2
        )
        self._text(screen, "落子记录", (rect.x + 22, rect.y + 9),
                   self.body_font, theme.TEXT_CLR)
        badge_right = rect.right - 12
        if replay_mode and total > 0:
            self.replay_end_button = pygame.Rect(rect.right - 34, rect.y + 7, 24, 20)
            self.replay_start_button = pygame.Rect(rect.right - 62, rect.y + 7, 24, 20)
            for b_rect, b_label in (
                (self.replay_start_button, "|<"),
                (self.replay_end_button, ">|"),
            ):
                theme.rrect(screen, b_rect, BUTTON_BG, 5)
                pygame.draw.rect(screen, theme.SIDE_LINE, b_rect, 1, border_radius=5)
                if self.small_font:
                    bs = self.small_font.render(b_label, True, theme.TEXT_CLR)
                    screen.blit(bs, bs.get_rect(center=b_rect.center))
            badge_right = self.replay_start_button.left - 8

        badge = (
            f"第 {game_no} 局 · {start + 1}-{end}/{total} 手"
            if max_offset > 0 else
            f"第 {game_no} 局 · 共 {total} 手"
        )
        if self.small_font:
            surf = self.small_font.render(badge, True, theme.DIM_CLR)
            screen.blit(surf, surf.get_rect(topright=(badge_right, rect.y + 10)))

        header_y = rect.y + 32
        pygame.draw.line(
            screen, PANEL_LINE, (rect.x + 10, header_y), (rect.right - 10, header_y), 1
        )

        if not moves_list:
            self._text(
                screen,
                "尚无落子，请红方先行",
                (rect.x + 16, rect.y + 48),
                self.body_font,
                theme.DIM_CLR,
            )
            return

        row_y = rect.y + 38
        for index, move in enumerate(rows):
            abs_step = start + index + 1
            if replay_mode and active_step is not None:
                is_active = (abs_step == active_step)
                is_future = (abs_step > active_step)
            else:
                is_active = (start + index == total - 1)
                is_future = False
            row_rect = pygame.Rect(rect.x + 8, row_y, rect.w - 16, 21)
            self.history_row_rects.append((row_rect, abs_step))
            if is_active:
                theme.rrect(screen, row_rect, theme.GOLD_SOFT, 6)
            elif index % 2 == 0:
                theme.rrect(screen, row_rect, ROW_ALT, 6)

            color = move.get("color")
            accent = self.red_color if color == RED else self.blue_color
            move_no = f"{int(move.get('no', 0)):>2}"
            cell = str(move.get("cell", "?"))
            reason = self._fit_text(
                str(move.get("reason", "")), self.body_font, rect.w - 124
            )
            num_clr = theme.FAINT_CLR if is_future else theme.DIM_CLR
            cell_clr = theme.DIM_CLR if is_future else theme.TEXT_CLR
            rsn_clr = theme.TEXT_CLR if is_active else num_clr
            self._text(screen, move_no, (rect.x + 14, row_y + 1),
                       self.body_font, num_clr)
            pygame.draw.circle(screen, accent, (rect.x + 48, row_y + 10), 5)
            self._text(screen, cell, (rect.x + 62, row_y + 1),
                       self.body_font, cell_clr)
            self._text(screen, reason, (rect.x + 108, row_y + 1),
                       self.body_font, rsn_clr)
            row_y += 22

    def _draw_ai_card(self, screen, explanation, search_stats,
                      ai_thinking=False, replay_mode=False):
        rect = self.ai_card
        self._draw_card_frame(screen, rect)
        pygame.draw.rect(
            screen, theme.GOLD_DEEP, (rect.x + 12, rect.y + 12, 4, 16), border_radius=2
        )
        if replay_mode:
            title = "复盘当前手摘要"
        elif ai_thinking and search_stats:
            title = "AI 实时思考候选"
        else:
            title = "AI 决策分析"
        self._text(screen, title, (rect.x + 22, rect.y + 10),
                   self.body_font, theme.TEXT_CLR)

        if replay_mode:
            pygame.draw.line(
                screen, PANEL_LINE,
                (rect.x + 10, rect.y + 36), (rect.right - 10, rect.y + 36), 1,
            )
            if not explanation:
                self._text(screen, "复盘起点（尚未落子）", (rect.x + 14, rect.y + 48),
                           self.body_font, theme.DIM_CLR)
                self._text(screen, "按 → / 空格 逐步回放，点击历史行跳转", (rect.x + 14, rect.y + 76),
                           self.small_font, theme.DIM_CLR)
                return
            elapsed = explanation.get("elapsed_ms")
            if elapsed is not None and self.small_font:
                ms_text = f"{float(elapsed):.1f} ms"
                surf = self.small_font.render(ms_text, True, theme.GOLD_DEEP)
                screen.blit(surf, surf.get_rect(topright=(rect.right - 12, rect.y + 11)))
            selected = explanation.get("selected_move")
            selected_text = cell_name(*selected) if selected else "-"
            side_txt = str(explanation.get("side_label", "") or "")
            step_no = explanation.get("step_no")
            head = f"第 {step_no} 手 · {side_txt} {selected_text}" if step_no else f"{side_txt} {selected_text}"
            self._text(screen, self._fit_text(head, self.body_font, rect.w - 24),
                       (rect.x + 14, rect.y + 46), self.body_font, theme.TEXT_CLR)
            tactic = str(explanation.get("tactic", "") or "棋手落子")
            self._text(screen, self._fit_text(f"落子说明：{tactic}", self.small_font, rect.w - 24),
                       (rect.x + 14, rect.y + 76), self.small_font, theme.DIM_CLR)
            self._text(screen, "← → / 右键步进 · Tab 切局 · [ ] 换存档",
                       (rect.x + 14, rect.bottom - 22), self.small_font, theme.GOLD_DEEP)
            return

        if ai_thinking and search_stats:
            pygame.draw.line(
                screen, PANEL_LINE,
                (rect.x + 10, rect.y + 36), (rect.right - 10, rect.y + 36), 1,
            )
            stats = list(search_stats)[:4]
            max_visits = max((int(item.get("visits", 0)) for item in stats), default=1)
            max_visits = max(1, max_visits)
            y = rect.y + 46
            bar_x = rect.x + 56
            bar_w = 148
            for idx, item in enumerate(stats):
                move = item.get("move")
                label = cell_name(*move) if move else "-"
                visits = int(item.get("visits", 0))
                score = item.get("score")
                if score is None:
                    score = item.get("value")
                pct = f" {int(round(float(score) * 100))}%" if score is not None else ""
                self._text(screen, label, (rect.x + 14, y),
                           self.body_font, theme.TEXT_CLR if idx == 0 else theme.DIM_CLR)
                theme.rrect(screen, (bar_x, y + 4, bar_w, 11), theme.CHIP, 4)
                fill_w = int(bar_w * visits / max_visits)
                if fill_w > 0:
                    bar_color = theme.GOLD_DEEP if idx == 0 else theme.GOLD
                    theme.rrect(screen, (bar_x, y + 4, fill_w, 11), bar_color, 4)
                self._text(screen, f"{visits}次{pct}", (bar_x + bar_w + 10, y),
                           self.small_font, theme.TEXT_CLR if idx == 0 else theme.DIM_CLR)
                y += 26
            self._text(screen, "按 M 可立即采用当前最佳着法落子", (rect.x + 14, rect.bottom - 20),
                       self.small_font, theme.GOLD_DEEP)
            return

        if explanation:
            elapsed = explanation.get("elapsed_ms")
            if elapsed is not None and self.small_font:
                ms_text = f"{float(elapsed):.1f} ms"
                surf = self.small_font.render(ms_text, True, theme.GOLD_DEEP)
                screen.blit(surf, surf.get_rect(topright=(rect.right - 12, rect.y + 11)))

            selected = explanation.get("selected_move")
            selected_text = cell_name(*selected) if selected else "-"
            tactic = str(explanation.get("tactic", ""))
            summary = self._fit_text(
                f"选择 {selected_text} · {tactic}", self.body_font, rect.w - 24
            )
            self._text(screen, summary, (rect.x + 14, rect.y + 34),
                       self.body_font, theme.TEXT_CLR)

            pygame.draw.line(
                screen, PANEL_LINE,
                (rect.x + 10, rect.y + 58), (rect.right - 10, rect.y + 58), 1,
            )

            meta = explanation.get("metadata") or {}
            pv_text = str(meta.get("pv_text", "") or "").strip()
            win_rate = meta.get("root_win_rate")
            max_cands = 3 if pv_text else 4
            candidates = list(explanation.get("candidates", ()))[:max_cands]
            if not candidates:
                self._text(screen, "等待下一步 AI 决策…", (rect.x + 14, rect.y + 72),
                           self.body_font, theme.DIM_CLR)
                return

            has_visits = any(item.get("visits") is not None for item in candidates)
            if has_visits:
                max_val = max(
                    (max(1, int(item.get("visits") or 0)) for item in candidates),
                    default=1,
                )
            else:
                vals = [
                    float(item.get("score"))
                    for item in candidates
                    if item.get("score") is not None
                ]
                min_v = min(vals) if vals else 0.0
                max_v = max(vals) if vals else 1.0
                span = max(1e-6, max_v - min_v)

            y = rect.y + 66
            bar_x = rect.x + 56
            bar_w = 148
            for idx, item in enumerate(candidates):
                move = item.get("move")
                label = cell_name(*move) if move else "-"
                visits = item.get("visits")
                score = item.get("score")
                if has_visits and visits is not None:
                    ratio = min(1.0, max(0.06, int(visits) / max_val))
                    pct = f" {int(round(float(score) * 100))}%" if score is not None else ""
                    metric = f"{int(visits):>3}次{pct}"
                elif score is not None:
                    ratio = min(1.0, max(0.12, (float(score) - min_v) / span))
                    metric = f"{float(score):>6.1f}"
                else:
                    ratio = 0.0
                    metric = "-"

                self._text(
                    screen,
                    label,
                    (rect.x + 14, y),
                    self.body_font,
                    theme.TEXT_CLR if idx == 0 else theme.DIM_CLR,
                )
                theme.rrect(screen, (bar_x, y + 4, bar_w, 11), theme.CHIP, 4)
                fill_w = int(bar_w * ratio)
                if fill_w > 0:
                    bar_color = theme.GOLD_DEEP if idx == 0 else theme.GOLD
                    theme.rrect(screen, (bar_x, y + 4, fill_w, 11), bar_color, 4)
                self._text(
                    screen,
                    metric,
                    (bar_x + bar_w + 10, y),
                    self.small_font,
                    theme.TEXT_CLR if idx == 0 else theme.DIM_CLR,
                )
                y += 22 if pv_text else 23
            if pv_text:
                wr_tag = f" ({float(win_rate)*100:.0f}%)" if win_rate is not None else ""
                pv_line = self._fit_text(f"主变 {pv_text}{wr_tag}", self.small_font, rect.w - 24)
                self._text(screen, pv_line, (rect.x + 14, y + 3),
                           self.small_font, theme.GOLD_DEEP)
            return

        if search_stats:
            pygame.draw.line(
                screen, PANEL_LINE,
                (rect.x + 10, rect.y + 36), (rect.right - 10, rect.y + 36), 1,
            )
            stats = list(search_stats)[:4]
            max_visits = max((int(item.get("visits", 0)) for item in stats), default=1)
            max_visits = max(1, max_visits)
            y = rect.y + 46
            bar_x = rect.x + 56
            bar_w = 176
            for idx, item in enumerate(stats):
                move = item.get("move")
                label = cell_name(*move) if move else "-"
                visits = int(item.get("visits", 0))
                self._text(screen, label, (rect.x + 14, y),
                           self.body_font, theme.TEXT_CLR)
                theme.rrect(screen, (bar_x, y + 4, bar_w, 11), theme.CHIP, 4)
                fill_w = int(bar_w * visits / max_visits)
                if fill_w > 0:
                    bar_color = theme.GOLD_DEEP if idx == 0 else theme.GOLD
                    theme.rrect(screen, (bar_x, y + 4, fill_w, 11), bar_color, 4)
                self._text(screen, f"{visits}次", (bar_x + bar_w + 10, y),
                           self.small_font, theme.DIM_CLR)
                y += 25
            return

        self._text(
            screen,
            "人机或观战落子后展示候选胜率",
            (rect.x + 14, rect.y + 44),
            self.body_font,
            theme.DIM_CLR,
        )

    def _draw_status_card(self, screen, status):
        rect = self.status_card
        self._draw_card_frame(screen, rect)
        pygame.draw.rect(
            screen, theme.SAGE, (rect.x + 12, rect.y + 10, 4, 14), border_radius=2
        )
        self._text(screen, "引擎与系统状态", (rect.x + 22, rect.y + 8),
                   self.small_font, theme.GOLD_DEEP)

        lines = [line.strip() for line in str(status).splitlines() if line.strip()]
        # 将 4 行信息压缩整理为 3 行高密度展示，保证 328px 宽内完整呈现且不越界
        display_lines = []
        if len(lines) >= 4:
            display_lines.append(f"{lines[0]} · {lines[1]}")
            display_lines.append(lines[2])
            display_lines.append(lines[3])
        else:
            display_lines = lines[:3]

        y = rect.y + 28
        for idx, line in enumerate(display_lines[:3]):
            text = self._fit_text(line, self.small_font, rect.w - 24)
            color = theme.TEXT_CLR if idx == 0 else theme.DIM_CLR
            self._text(screen, text, (rect.x + 12, y), self.small_font, color)
            y += 20

    @staticmethod
    def _fit_text(text, font, max_width):
        if font is None or not text:
            return text
        if font.size(text)[0] <= max_width:
            return text
        trimmed = text
        while len(trimmed) > 1 and font.size(trimmed + "…")[0] > max_width:
            trimmed = trimmed[:-1]
        return trimmed + "…"

    @staticmethod
    def _text(screen, text, pos, font, color):
        if font is None:
            return
        screen.blit(font.render(str(text), True, color), pos)
