# -*- coding: utf-8 -*-
"""宽屏双栏开始页、顶部竞赛栏、底部快捷栏、复盘横幅与结算覆盖层绘制。"""
import math
import os
import random

import pygame

from game_mode import GameMode
from hex_board import BLUE, RED, cell_name
from ui import theme
from ui.board_renderer import BOARD_W, WINDOW_H, hex_corners
from ui.history_panel import PANEL_W

WINDOW_W = BOARD_W + PANEL_W
CNAMES = {RED: "红方", BLUE: "蓝方"}


def make_confetti(renderer):
    """生成一次获胜动画使用的彩纸参数。"""
    rng = random.Random(20261025)
    colors = [
        renderer.CC[RED], renderer.CL[RED], renderer.CC[BLUE],
        renderer.CL[BLUE], theme.GOLD, theme.SAGE,
    ]
    particles = []
    for _ in range(54):
        particles.append((
            rng.uniform(24, BOARD_W - 24),
            rng.uniform(-WINDOW_H * 0.7, -20),
            rng.uniform(-45, 45),
            rng.uniform(95, 210),
            rng.uniform(3, 7),
            rng.choice(colors),
            rng.uniform(0, math.tau),
            rng.uniform(2.0, 6.0),
        ))
    return particles


class OverlayRenderer:
    """绘制顶部竞赛栏、底部栏、左右双栏开始页、复盘条与结算页。"""

    def __init__(self, game):
        self.game = game

    def blit(self, text, pos, font, color, anchor="topleft"):
        surface = font.render(text, True, color)
        rect = surface.get_rect(**{anchor: pos})
        self.game.screen.blit(surface, rect)
        return rect

    @staticmethod
    def _pulse():
        return 0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.004)

    def draw_hud(self):
        if self.game.state == self.game.S_START:
            return
        if self.game.state == self.game.S_REPLAY:
            self._draw_bottom_bar(replay_mode=True)
            return
        self._draw_top_bar()
        self._draw_bottom_bar(replay_mode=False)

    def _draw_top_bar(self):
        screen = self.game.screen
        pygame.draw.rect(screen, theme.BAR, (0, 0, BOARD_W, 64))
        pygame.draw.line(screen, theme.BAR_LINE, (0, 63), (BOARD_W, 63), 2)

        # 左区：局号徽章 + 对局中快捷“主页/重开”按钮 + 模式/先手说明
        badge_rect = pygame.Rect(18, 12, 86, 26)
        theme.rrect(screen, badge_rect, theme.GOLD_SOFT, 8)
        pygame.draw.rect(screen, theme.GOLD, badge_rect, 1, border_radius=8)
        self.blit(f"第 {self.game.game_no}/2 局", badge_rect.center,
                  self.game.font_xs, theme.GOLD_DEEP, anchor="center")

        self.game.top_buttons = []
        if self.game.state == self.game.S_PLAY:
            mouse = self.game._to_canvas(pygame.mouse.get_pos())
            for rect, label, action in (
                (pygame.Rect(112, 12, 54, 26), "主页", "home"),
                (pygame.Rect(172, 12, 54, 26), "重开", "rematch"),
            ):
                self.game.top_buttons.append((rect, action))
                hovered = rect.collidepoint(mouse)
                fill = theme.SIDE_BUTTON_HOVER if hovered else theme.PANEL
                border = theme.GOLD_DEEP if hovered else theme.CHIP_EDGE
                theme.rrect(screen, rect, fill, 7)
                pygame.draw.rect(screen, border, rect, 1, border_radius=7)
                self.blit(label, rect.center, self.game.font_xs,
                          theme.TEXT_CLR, anchor="center")

        mode_text = self.game.mode.label if self.game.mode else "未选择"
        red_name = self.game.player_label(self.game.red_player)
        self.blit(f"{mode_text} · {red_name} 执红先手", (18, 42),
                  self.game.font_xs, theme.DIM_CLR)

        # 中区：居中比分牌胶囊
        p1, p2 = self.game.match_scores
        p1_color = self.game.renderer.main_color(
            RED if self.game.red_player == 1 else BLUE
        )
        p2_color = self.game.renderer.main_color(
            RED if self.game.red_player == 2 else BLUE
        )
        score_text = (
            f"{self.game.player_label(1)}   {p1} : {p2}   "
            f"{self.game.player_label(2)}"
        )
        score_surf = self.game.font_m.render(score_text, True, theme.TEXT_CLR)
        pill_w = max(230, score_surf.get_width() + 56)
        pill_rect = pygame.Rect(0, 12, pill_w, 40)
        pill_rect.centerx = BOARD_W // 2
        theme.rrect(screen, pill_rect, theme.PANEL, 12)
        pygame.draw.rect(screen, theme.CHIP_EDGE, pill_rect, 1, border_radius=12)
        pygame.draw.circle(screen, p1_color, (pill_rect.left + 16, pill_rect.centery), 5)
        pygame.draw.circle(screen, p2_color, (pill_rect.right - 16, pill_rect.centery), 5)
        screen.blit(score_surf, score_surf.get_rect(center=pill_rect.center))

        # 右区：当前回合动态脉冲胶囊
        if self.game.state != self.game.S_PLAY:
            return
        color = self.game.engine.current_color
        if color is None:
            return
        if self.game.mode == GameMode.AI_VS_AI and self.game.paused:
            text = "已暂停 · 空格继续"
            accent = theme.GOLD_DEEP
        else:
            owner = self.game.player_label(self.game.player_of(color))
            if self.game.is_human_turn():
                text = f"{CNAMES[color]} · {owner} 行棋"
            elif "AI" in owner:
                text = f"{CNAMES[color]} · {owner} 思考中"
            else:
                text = f"{CNAMES[color]} · {owner} AI 思考中"
            accent = self.game.renderer.main_color(color)

        font = self.game.font_xs
        surface = font.render(text, True, theme.TEXT_CLR)
        width = surface.get_width() + 42
        rect = pygame.Rect(BOARD_W - 18 - width, 16, width, 32)
        theme.rrect(screen, rect, theme.PANEL, 16)
        pygame.draw.rect(screen, accent, rect, 1, border_radius=16)
        radius = 4 + int(round(self._pulse()))
        pygame.draw.circle(screen, accent, (rect.x + 16, rect.centery), radius)
        screen.blit(surface, surface.get_rect(midleft=(rect.x + 28, rect.centery)))

    def _draw_bottom_bar(self, replay_mode=False):
        screen = self.game.screen
        top = WINDOW_H - 44
        pygame.draw.rect(screen, theme.BAR, (0, top, BOARD_W, 44))
        pygame.draw.line(screen, theme.BAR_LINE, (0, top), (BOARD_W, top), 1)
        cy = top + 22

        is_vs_ai = self.game.mode in (
            GameMode.HUMAN_RED_VS_AI, GameMode.HUMAN_BLUE_VS_AI
        )
        coord_input = getattr(self.game, "coord_input", "")
        coord_error = getattr(self.game, "coord_error", "")

        # 优先展示键盘输入坐标条
        if not replay_mode and self.game.state == self.game.S_PLAY and (coord_input or coord_error):
            preview = self.game.preview_coord_cell()
            if coord_error and not coord_input:
                note = f"输入提示：{coord_error}"
                pill_bg = (252, 232, 228)
                pill_border = (196, 56, 48)
                text_clr = (156, 36, 32)
            else:
                state_tag = ""
                if preview is not None:
                    if self.game.board.is_empty(*preview):
                        state_tag = f" · 第{preview[1] + 1}行第{chr(65 + preview[0])}列"
                    else:
                        state_tag = " · 已有棋子"
                elif coord_error:
                    state_tag = f"  ({coord_error})"
                note = f"输入落子坐标：{coord_input}_{state_tag}"
                bad = (preview is not None and not self.game.board.is_empty(*preview)) or bool(coord_error)
                pill_bg = (252, 232, 228) if bad else theme.GOLD_SOFT
                pill_border = (196, 56, 48) if bad else theme.GOLD_DEEP
                text_clr = (156, 36, 32) if bad else theme.TEXT_CLR

            surf = self.game.font_s.render(note, True, text_clr)
            pill = pygame.Rect(16, top + 6, min(BOARD_W - 290, surf.get_width() + 28), 32)
            theme.rrect(screen, pill, pill_bg, 10)
            pygame.draw.rect(screen, pill_border, pill, 2, border_radius=10)
            screen.blit(surf, surf.get_rect(midleft=(pill.x + 14, cy)))

            self.blit(
                "Enter 确认落子 · Backspace 退格 · Esc 清空",
                (BOARD_W - 18, cy),
                self.game.font_xs,
                theme.DIM_CLR,
                anchor="midright",
            )
            return

        heat_tag = "H热图*" if getattr(self.game, "show_ownership", False) else "H热图"
        num_tag = "N手数*" if getattr(self.game, "show_move_numbers", False) else "N手数"
        pv_tag = "V主变*" if getattr(self.game, "show_pv_overlay", False) else "V主变"
        shortcuts = (
            "← →/右键 步进 · Tab 切局 · [ ] 换存档 · Esc 退出"
            if replay_mode else
            f"Ctrl+Z悔棋 · C配色 · {num_tag} · {heat_tag} · {pv_tag} · M快下 · F5复盘"
        )
        sc_surf = self.game.font_xs.render(shortcuts, True, theme.DIM_CLR)
        sc_rect = sc_surf.get_rect(midright=(BOARD_W - 16, cy))
        screen.blit(sc_surf, sc_rect)
        max_pill_w = max(180, sc_rect.left - 30)

        last = (
            self.game.replay.last_move
            if replay_mode and self.game.replay is not None
            else self.game.last_move
        )
        if last:
            q, r, color, reason = last
            accent = self.game.renderer.main_color(color)
            cname = cell_name(q, r)
            ai_moved = (
                not replay_mode
                and is_vs_ai
                and not self.game.is_human_color(color)
            )
            if ai_moved:
                ai_rec = getattr(self.game, "last_ai_move", None)
                ms_tag = f" · {ai_rec[4]:.0f}ms" if ai_rec and ai_rec[:3] == (q, r, color) else ""
                note = f"AI({CNAMES[color][:1]})落子 {cname}（{r + 1}行{chr(65 + q)}列）{ms_tag}"
                pill_bg = theme.GOLD_SOFT
                pill_border = accent
                border_w = 2
            else:
                note = f"上一手 {CNAMES[color]} · {cname}"
                if reason:
                    note += f" · {str(reason)}"
                pill_bg = theme.PANEL
                pill_border = theme.CHIP_EDGE
                border_w = 1
            max_txt_w = max(80, max_pill_w - 36)
            trimmed = note
            if self.game.font_s.size(trimmed)[0] > max_txt_w:
                while len(trimmed) > 1 and self.game.font_s.size(trimmed + "…")[0] > max_txt_w:
                    trimmed = trimmed[:-1]
                trimmed += "…"
            surf = self.game.font_s.render(trimmed, True, theme.TEXT_CLR)
            pill = pygame.Rect(16, top + 7, min(max_pill_w, surf.get_width() + 36), 30)
            theme.rrect(screen, pill, pill_bg, 10)
            pygame.draw.rect(screen, pill_border, pill, border_w, border_radius=10)
            pygame.draw.circle(screen, accent, (pill.x + 15, cy), 5)
            pygame.draw.circle(screen, self.game.renderer.CD[color], (pill.x + 15, cy), 5, 1)
            screen.blit(surf, surf.get_rect(midleft=(pill.x + 27, cy)))
        else:
            prompt = (
                "复盘起点 · 按 → 或空格步进"
                if replay_mode else
                "红方先行，点击空位或输坐标（如 6F + Enter）"
            )
            trimmed = prompt
            if self.game.font_xs.size(trimmed)[0] > max_pill_w:
                while len(trimmed) > 1 and self.game.font_xs.size(trimmed + "…")[0] > max_pill_w:
                    trimmed = trimmed[:-1]
                trimmed += "…"
            self.blit(trimmed, (20, cy), self.game.font_xs,
                      theme.DIM_CLR, anchor="midleft")

    def draw_start_screen(self):
        screen = self.game.screen
        screen.blit(theme.veil_surface(*screen.get_size(), color=theme.INK_TOP, alpha=236), (0, 0))
        elapsed = pygame.time.get_ticks() - self.game.intro_at

        def ramp(start, duration=360):
            value = min(1.0, max(0.0, (elapsed - start) / duration))
            return 1 - (1 - value) ** 3

        # 柔和几何六边形背景装饰
        decoration = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        for cx, cy, size, color, alpha in (
            (84, 110, 52, self.game.renderer.CC[RED], 56),
            (WINDOW_W - 86, 130, 62, self.game.renderer.CC[BLUE], 48),
            (110, WINDOW_H - 108, 56, theme.GOLD, 52),
            (WINDOW_W - 108, WINDOW_H - 120, 48, theme.SAGE, 54),
        ):
            pygame.draw.polygon(decoration, (*color, alpha), hex_corners(cx, cy, size))
        decoration.set_alpha(int(255 * ramp(0, 420)))
        screen.blit(decoration, (0, 0))

        # 居中主舞台双栏卡片（1040 × 560）
        hero = pygame.Rect(0, 0, 1040, 560)
        hero.center = (WINDOW_W // 2, WINDOW_H // 2 - 4)
        panel = theme.panel_surface(hero, theme.GOLD_DEEP, fill=theme.PANEL, radius=20)
        screen.blit(panel, (hero.x - 14, hero.y - 14))

        # 中间垂直分割线
        divider_x = hero.x + 474
        pygame.draw.line(
            screen, theme.PANEL_EDGE,
            (divider_x, hero.y + 38), (divider_x, hero.bottom - 38), 1,
        )

        # ---- 左栏：品牌徽标、标题与棋规概览 ----
        left_cx = hero.x + 237
        amount = ramp(80, 400)
        if amount:
            emblem_y = hero.y + 84
            pygame.draw.polygon(screen, theme.GOLD_DEEP,
                                hex_corners(left_cx, emblem_y, 30), 3)
            pygame.draw.polygon(screen, theme.GOLD,
                                hex_corners(left_cx, emblem_y, 18))
            pygame.draw.polygon(screen, theme.PANEL,
                                hex_corners(left_cx, emblem_y, 8))
            title = self.game.font_xl.render("海克斯棋", True, theme.TEXT_CLR)
            title.set_alpha(int(255 * amount))
            screen.blit(
                title,
                title.get_rect(center=(left_cx, hero.y + 158 + (1 - amount) * 10)),
            )
            sub = self.game.font_xs.render(
                "H E X   ·   11 × 11   连 路 即 胜", True, theme.GOLD_DEEP
            )
            sub.set_alpha(int(255 * amount))
            screen.blit(sub, sub.get_rect(center=(left_cx, hero.y + 206)))

        rules_box = pygame.Rect(hero.x + 42, hero.y + 240, 390, 224)
        theme.rrect(screen, rules_box, theme.SIDE_ALT, 14)
        pygame.draw.rect(screen, theme.CHIP_EDGE, rules_box, 1, border_radius=14)
        self.blit("核心棋规与赛制", (rules_box.x + 20, rules_box.y + 16),
                  self.game.font_s, theme.GOLD_DEEP)
        rules = (
            (self.game.renderer.CC[RED], "红方先行，连通上下水平红边获胜"),
            (self.game.renderer.CC[BLUE], "蓝方后手，连通左右斜向蓝边获胜"),
            (theme.GOLD_DEEP, "两局交换先手赛制 · 单局无和棋"),
            (theme.SAGE, "坐标先纵后横：6F = 第 6 行第 F 列"),
        )
        ry = rules_box.y + 56
        for index, (color, text) in enumerate(rules):
            a = ramp(240 + index * 70, 260)
            if not a:
                ry += 38
                continue
            pygame.draw.circle(screen, color, (rules_box.x + 26, ry + 10), 5)
            surf = self.game.font_s.render(text, True, theme.TEXT_CLR)
            surf.set_alpha(int(255 * a))
            screen.blit(surf, (rules_box.x + 42, ry))
            ry += 38

        cb_status = "色盲友好配色：开" if self.game.colorblind else "暖砂标准配色"
        self.blit(f"{cb_status}  ·  按 C 切换  ·  Esc 退出",
                  (left_cx, hero.bottom - 34),
                  self.game.font_xs, theme.DIM_CLR, anchor="center")

        # ---- 右栏：AI 难度档位选择 + 4 张模式卡片 ----
        right_x = divider_x + 42
        card_w = hero.right - right_x - 42
        mouse = self.game._to_canvas(pygame.mouse.get_pos())

        self.blit("AI 对战难度", (right_x, hero.y + 32),
                  self.game.font_s, theme.GOLD_DEEP)
        self.game.difficulty_buttons = []
        difficulties = getattr(self.game, "AI_DIFFICULTIES", None)
        if difficulties is None:
            import hex_game as _hg
            difficulties = _hg.AI_DIFFICULTIES
        gap = 8
        pill_w = (card_w - gap * (len(difficulties) - 1)) // len(difficulties)
        pill_y = hero.y + 60
        selected_desc = ""
        for idx, (key, label, desc) in enumerate(difficulties):
            pill = pygame.Rect(right_x + idx * (pill_w + gap), pill_y, pill_w, 34)
            self.game.difficulty_buttons.append((pill, key))
            selected = self.game.ai_difficulty == key
            hovered = pill.collidepoint(mouse)
            if selected:
                selected_desc = desc
                if key == "pro" and getattr(self.game, "gpu_puct_ready", False):
                    selected_desc = "RTX 5060 GPU-PUCT · 3–8s 自适应 · 60s 预思考 · HexNetV7"
                fill, border, txt_clr = theme.GOLD_DEEP, theme.GOLD_DEEP, theme.WHITE
            elif hovered:
                fill, border, txt_clr = theme.GOLD_SOFT, theme.GOLD_DEEP, theme.TEXT_CLR
            else:
                fill, border, txt_clr = theme.SIDE_CARD, theme.CHIP_EDGE, theme.TEXT_CLR
            theme.rrect(screen, pill, fill, 9)
            pygame.draw.rect(screen, border, pill, 1, border_radius=9)
            surf = self.game.font_xs.render(label, True, txt_clr)
            screen.blit(surf, surf.get_rect(center=pill.center))

        if selected_desc:
            fitted_desc = selected_desc
            if self.game.font_xs.size(fitted_desc)[0] > card_w:
                while len(fitted_desc) > 1 and self.game.font_xs.size(fitted_desc + "…")[0] > card_w:
                    fitted_desc = fitted_desc[:-1]
                fitted_desc += "…"
            self.blit(fitted_desc, (right_x, hero.y + 100),
                      self.game.font_xs, theme.DIM_CLR)

        self.blit("选择对战模式", (right_x, hero.y + 128),
                  self.game.font_m, theme.TEXT_CLR)
        self.blit("点击卡片或按数字键 1–4 立即开局", (right_x + 148, hero.y + 134),
                  self.game.font_xs, theme.DIM_CLR)

        self.game.mode_buttons = []
        y = hero.y + 166
        card_h = 78
        for index, mode in enumerate(sorted(GameMode)):
            rect = pygame.Rect(right_x, y, card_w, card_h)
            self.game.mode_buttons.append((rect, mode))
            a = ramp(220 + index * 70, 300)
            if not a:
                y += card_h + 14
                continue
            hover = rect.collidepoint(mouse)
            card = pygame.Surface((card_w + 16, card_h + 16), pygame.SRCALPHA)
            body = pygame.Rect(8, 8, card_w, card_h)
            theme.rrect(card, body, theme.PANEL_HI if hover else theme.SIDE_CARD, 14)
            pygame.draw.rect(
                card,
                theme.GOLD_DEEP if hover else theme.CHIP_EDGE,
                body,
                2 if hover else 1,
                border_radius=14,
            )
            badge = pygame.Rect(22, 22, 38, 38)
            theme.rrect(card, badge, theme.GOLD if hover else theme.GOLD_SOFT, 10)
            num_color = theme.WHITE if hover else theme.GOLD_DEEP
            number = self.game.font_m.render(str(mode.value), True, num_color)
            card.blit(number, number.get_rect(center=badge.center))

            title = self.game.font_m.render(mode.label, True, theme.TEXT_CLR)
            card.blit(title, title.get_rect(midleft=(76, 32)))
            desc = self.game.font_xs.render(mode.description, True, theme.DIM_CLR)
            card.blit(desc, desc.get_rect(midleft=(76, 58)))

            arrow = self.game.font_m.render("→", True,
                                            theme.GOLD_DEEP if hover else theme.FAINT_CLR)
            card.blit(arrow, arrow.get_rect(midright=(card_w - 14, 46)))

            card.set_alpha(int(255 * a))
            offset = (1 - a) * 14 - (2 if hover else 0)
            screen.blit(card, (right_x - 8, y - 8 + offset))
            y += card_h + 14

    def _draw_overlay_button(self, screen, rect, label, mouse,
                             *, primary=False, accent=None, font=None):
        hovered = rect.collidepoint(mouse)
        font = font or self.game.font_s
        if primary:
            base = accent or theme.GOLD_DEEP
            fill = theme.lerp_color(base, theme.GOLD, 0.22) if hovered else base
            border = theme.GOLD_DEEP if accent is None else accent
            text_color = theme.WHITE
        else:
            fill = theme.SIDE_BUTTON_HOVER if hovered else theme.SIDE_CARD
            border = theme.GOLD_DEEP if hovered else theme.CHIP_EDGE
            text_color = theme.TEXT_CLR
        theme.rrect(screen, rect, fill, 10)
        pygame.draw.rect(screen, border, rect, 2 if hovered else 1, border_radius=10)
        surf = font.render(label, True, text_color)
        screen.blit(surf, surf.get_rect(center=rect.center))

    def _draw_dismissed_postgame_bar(self, is_match_end=False):
        """收起终局弹窗后在棋盘顶部安全区（y=68..100）显示的轻巧操作条，不遮挡棋盘与坐标。"""
        game = self.game
        screen = game.screen
        mouse = game._to_canvas(pygame.mouse.get_pos())
        game.overlay_buttons = []
        game.overlay_rect = pygame.Rect(0, 0, 0, 0)

        bar = pygame.Rect(20, 68, BOARD_W - 40, 30)
        theme.rrect(screen, bar, theme.GOLD_SOFT, 9)
        pygame.draw.rect(screen, theme.GOLD, bar, 1, border_radius=9)

        p1, p2 = game.match_scores
        if is_match_end:
            summary = f"本场已结束 · 最终比分 {p1} : {p2}（按 Esc 可重新展开结算）"
            primary_label, primary_action = "同模式再来", "rematch"
        else:
            who = CNAMES.get(game.winner, "")
            summary = f"第 {game.game_no} 局已结束 · {who}获胜（正在观摩终局胜路）"
            primary_label = (
                "进入第 2 局" if game.game_no < 2 else "查看总结算"
            )
            primary_action = "advance"

        self.blit(summary, (bar.x + 14, bar.centery),
                  game.font_xs, theme.TEXT_CLR, anchor="midleft")

        btn_h = 24
        btn_y = bar.centery - btn_h // 2
        right = bar.right - 8
        specs = (
            (primary_label, primary_action, 96, True),
            ("复盘本场", "replay", 82, False),
            ("展开结算", "show_overlay", 82, False),
        )
        for label, action, width, is_primary in specs:
            rect = pygame.Rect(right - width, btn_y, width, btn_h)
            game.overlay_buttons.append((rect, action))
            self._draw_overlay_button(
                screen, rect, label, mouse,
                primary=is_primary, font=game.font_xs,
            )
            right -= width + 8

    def draw_win_banner(self):
        game = self.game
        if game.overlay_dismissed:
            self._draw_dismissed_postgame_bar(is_match_end=False)
            return

        screen = game.screen
        mouse = game._to_canvas(pygame.mouse.get_pos())
        game.overlay_buttons = []

        # 仅在左侧棋盘区覆盖轻柔遮罩，右侧控制台全程清晰可交互
        screen.blit(theme.veil_surface(BOARD_W, WINDOW_H, alpha=168), (0, 0))
        elapsed = pygame.time.get_ticks() - (game.win_at or 0)
        self._draw_confetti(elapsed)

        winner = game.winner
        accent = game.renderer.main_color(winner)
        rect = pygame.Rect(0, 0, 520, 366)
        rect.center = (BOARD_W // 2, WINDOW_H // 2)
        game.overlay_rect = rect
        panel = theme.panel_surface(rect, accent)
        screen.blit(panel, (rect.x - 14, rect.y - 14))

        cx = rect.centerx
        medal_y = rect.y + 48
        pygame.draw.polygon(screen, accent, [
            (cx - 16, medal_y - 29), (cx - 5, medal_y - 10), (cx - 12, medal_y - 5)
        ])
        pygame.draw.polygon(screen, accent, [
            (cx + 16, medal_y - 29), (cx + 5, medal_y - 10), (cx + 12, medal_y - 5)
        ])
        pygame.draw.circle(screen, theme.GOLD_DEEP, (cx, medal_y), 17)
        pygame.draw.circle(screen, theme.GOLD, (cx, medal_y), 14)
        pygame.draw.polygon(screen, accent, hex_corners(cx, medal_y, 7))

        self.blit(f"第 {game.game_no} / 2 局 · GAME OVER", (cx, rect.y + 82),
                  game.font_xs, theme.GOLD_DEEP, anchor="center")
        self._glow_text(f"{CNAMES[winner]}获胜", game.font_l, accent,
                        (cx, rect.y + 124))
        how = "连通了上下红色边界" if winner == RED else "连通了左右蓝色边界"
        who = game.player_label(game.player_of(winner))
        self.blit(f"{who} · {how}", (cx, rect.y + 164),
                  game.font_s, theme.TEXT_CLR, anchor="center")
        p1, p2 = game.match_scores
        self.blit(
            f"当前总比分  {game.player_label(1)}  {p1} : {p2}  {game.player_label(2)}",
            (cx, rect.y + 194), game.font_xs, theme.GOLD_DEEP, anchor="center",
        )
        pygame.draw.line(screen, theme.CHIP_EDGE,
                         (rect.x + 36, rect.y + 216), (rect.right - 36, rect.y + 216))

        # 显式操作按钮（防误触）
        inner_x = rect.x + 36
        inner_w = rect.w - 72
        primary_rect = pygame.Rect(inner_x, rect.y + 232, inner_w, 44)
        primary_label = (
            "进入第 2 局 · 交换红蓝先手 (空格)"
            if game.game_no < 2 else
            "查看本场总结算与战报 (空格)"
        )
        game.overlay_buttons.append((primary_rect, "advance"))
        self._draw_overlay_button(
            screen, primary_rect, primary_label, mouse, primary=True, accent=accent
        )

        half_w = (inner_w - 14) // 2
        view_rect = pygame.Rect(inner_x, rect.y + 288, half_w, 40)
        replay_rect = pygame.Rect(inner_x + half_w + 14, rect.y + 288, half_w, 40)
        game.overlay_buttons.append((view_rect, "dismiss"))
        game.overlay_buttons.append((replay_rect, "replay"))
        self._draw_overlay_button(screen, view_rect, "收起查看棋盘 (Esc)", mouse, font=game.font_xs)
        self._draw_overlay_button(
            screen, replay_rect,
            "复盘第 1 局" if game.game_no < 2 else "复盘本场",
            mouse, font=game.font_xs,
        )

        self.blit("点弹窗外空白可收起看胜路 · 右侧工具栏可直接保存/分析",
                  (cx, rect.bottom - 18), game.font_xs, theme.DIM_CLR, anchor="center")

    def draw_match_end(self):
        game = self.game
        if game.overlay_dismissed:
            self._draw_dismissed_postgame_bar(is_match_end=True)
            return

        screen = game.screen
        mouse = game._to_canvas(pygame.mouse.get_pos())
        game.overlay_buttons = []

        # 仅遮罩左侧棋盘区，右侧控制台全程可交互
        screen.blit(theme.veil_surface(BOARD_W, WINDOW_H, alpha=176), (0, 0))
        rect = pygame.Rect(0, 0, 580, 424)
        rect.center = (BOARD_W // 2, WINDOW_H // 2)
        game.overlay_rect = rect
        panel = theme.panel_surface(rect, theme.GOLD_DEEP)
        screen.blit(panel, (rect.x - 14, rect.y - 14))

        cx = rect.centerx
        self._glow_text("本场结束", game.font_l, theme.TEXT_CLR, (cx, rect.y + 48))

        p1, p2 = game.match_scores
        name1 = game.player_label(1)
        name2 = game.player_label(2)
        self.blit(f"{name1}   {p1}  :  {p2}   {name2}",
                  (cx, rect.y + 102), game.font_m,
                  theme.GOLD_DEEP, anchor="center")

        if p1 == p2:
            verdict = "两局 1 : 1 战平 · 单局无和棋，总分可平"
            verdict_color = theme.TEXT_CLR
        else:
            winner = 1 if p1 > p2 else 2
            verdict = f"{game.player_label(winner)} 本场获胜"
            verdict_color = theme.GOLD_DEEP
        self.blit(verdict, (cx, rect.y + 138), game.font_s,
                  verdict_color, anchor="center")

        # 两局逐局摘要条
        summary_parts = []
        for res in game.engine.results:
            gno = res["game"]
            moves_cnt = len(game.engine.game_moves(gno))
            w_name = CNAMES.get(res["winner_color"], "")
            summary_parts.append(f"第 {gno} 局：{w_name}胜 ({moves_cnt}手)")
        if summary_parts:
            strip = pygame.Rect(rect.x + 32, rect.y + 162, rect.w - 64, 30)
            theme.rrect(screen, strip, theme.SIDE_ALT, 8)
            pygame.draw.rect(screen, theme.CHIP_EDGE, strip, 1, border_radius=8)
            self.blit("   ·   ".join(summary_parts), strip.center,
                      game.font_xs, theme.DIM_CLR, anchor="center")

        pygame.draw.line(screen, theme.CHIP_EDGE,
                         (rect.x + 32, rect.y + 206), (rect.right - 32, rect.y + 206))

        # 按钮区：两排 3 列明确功能分区
        inner_x = rect.x + 32
        inner_w = rect.w - 64
        gap = 12
        col_w = (inner_w - gap * 2) // 3

        row1_y = rect.y + 222
        row1 = (
            ("复盘本场", "replay", True),
            ("导出报告", "export", False),
            ("保存记录", "save", False),
        )
        for idx, (label, action, is_primary) in enumerate(row1):
            btn = pygame.Rect(inner_x + idx * (col_w + gap), row1_y, col_w, 44)
            game.overlay_buttons.append((btn, action))
            self._draw_overlay_button(
                screen, btn, label, mouse, primary=is_primary, font=game.font_s
            )

        row2_y = rect.y + 278
        row2 = (
            ("查看棋盘 (Esc)", "dismiss", False),
            ("同模式再来", "rematch", False),
            ("返回主页", "home", False),
        )
        for idx, (label, action, is_primary) in enumerate(row2):
            btn = pygame.Rect(inner_x + idx * (col_w + gap), row2_y, col_w, 42)
            game.overlay_buttons.append((btn, action))
            self._draw_overlay_button(
                screen, btn, label, mouse, primary=is_primary, font=game.font_xs
            )

        # 底部就地状态反馈区（含导出后“打开报告目录”快捷按钮）
        footer_y = rect.y + 338
        footer_box = pygame.Rect(inner_x, footer_y, inner_w, 42)
        theme.rrect(screen, footer_box, theme.SIDE_CARD, 10)
        pygame.draw.rect(screen, theme.CHIP_EDGE, footer_box, 1, border_radius=10)

        has_report = (
            game.match_report_dir is not None
            and os.path.isdir(str(game.match_report_dir))
        )
        feedback = (
            game.panel_message
            or "比赛已完整保留：可随时复盘两局、保存记录或导出战报"
        )
        max_text_w = footer_box.w - (132 if has_report else 24)
        trimmed = feedback
        while len(trimmed) > 1 and game.font_xs.size(trimmed)[0] > max_text_w:
            trimmed = trimmed[:-2] + "…"
        self.blit(trimmed, (footer_box.x + 12, footer_box.centery),
                  game.font_xs,
                  theme.GOLD_DEEP if game.panel_message else theme.DIM_CLR,
                  anchor="midleft")
        if has_report:
            open_btn = pygame.Rect(footer_box.right - 114, footer_box.y + 6, 106, 30)
            game.overlay_buttons.append((open_btn, "open_report_dir"))
            self._draw_overlay_button(
                screen, open_btn, "打开报告目录", mouse, font=game.font_xs
            )

        self.blit("点击弹窗外棋盘空白仅收起弹窗，不会清空本场对局",
                  (cx, rect.bottom - 20), game.font_xs, theme.DIM_CLR, anchor="center")

    def draw_replay_banner(self):
        game = self.game
        if game.replay is None:
            return
        screen = game.screen
        pygame.draw.rect(screen, theme.BAR, (0, 0, BOARD_W, 64))
        pygame.draw.line(screen, theme.BAR_LINE, (0, 63), (BOARD_W, 63), 2)

        cx = BOARD_W // 2
        text = f"复盘第 {game.replay.game_no} 局 · 第 {game.replay.step}/{game.replay.total_moves} 手"
        if len(game.replay.available_games) > 1:
            text += " · Tab 切局"
        surface = game.font_m.render(text, True, theme.GOLD_DEEP)
        pill = pygame.Rect(0, 12, surface.get_width() + 44, 40)
        pill.centerx = cx
        theme.rrect(screen, pill, theme.PANEL, 12)
        pygame.draw.rect(screen, theme.GOLD, pill, 1, border_radius=12)
        screen.blit(surface, surface.get_rect(center=pill.center))

    def _draw_confetti(self, elapsed_ms):
        game = self.game
        if not game.confetti:
            return
        elapsed = max(0.0, elapsed_ms / 1000.0)
        for x0, y0, vx, vy, size, color, phase, spin in game.confetti:
            x = x0 + vx * elapsed + math.sin(elapsed * 3 + phase) * 18
            y = y0 + vy * elapsed + 90 * elapsed * elapsed
            if y < -20 or y > WINDOW_H + 20:
                continue
            angle = phase + spin * elapsed
            dx = math.cos(angle) * size
            dy = math.sin(angle) * size
            pygame.draw.line(game.screen, color,
                             (x - dx, y - dy), (x + dx, y + dy), 2)
            pygame.draw.circle(game.screen, color, (int(x), int(y)), max(1, int(size / 3)))

    def _glow_text(self, text, font, color, center):
        screen = self.game.screen
        base = font.render(text, True, color)
        halo = font.render(text, True, theme.GOLD_DEEP)
        halo = pygame.transform.smoothscale(
            halo, (max(1, halo.get_width() // 2), max(1, halo.get_height() // 2))
        )
        halo = pygame.transform.smoothscale(
            halo, (base.get_width() + 16, base.get_height() + 16)
        )
        halo.set_alpha(40)
        screen.blit(halo, halo.get_rect(center=center))
        rect = base.get_rect(center=center)
        screen.blit(base, rect)
        return rect
