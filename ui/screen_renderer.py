# -*- coding: utf-8 -*-
"""宽屏双栏开始页、顶部竞赛栏、底部快捷栏、复盘横幅与结算覆盖层绘制。"""
import math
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
            rng.uniform(24, WINDOW_W - 24),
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

        # 左区：局号徽章 + 模式/先手说明
        badge_rect = pygame.Rect(18, 12, 86, 26)
        theme.rrect(screen, badge_rect, theme.GOLD_SOFT, 8)
        pygame.draw.rect(screen, theme.GOLD, badge_rect, 1, border_radius=8)
        self.blit(f"第 {self.game.game_no}/2 局", badge_rect.center,
                  self.game.font_xs, theme.GOLD_DEEP, anchor="center")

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

        last = (
            self.game.replay.last_move
            if replay_mode and self.game.replay is not None
            else self.game.last_move
        )
        if last:
            q, r, color, reason = last
            accent = self.game.renderer.main_color(color)
            note = f"上一手 {CNAMES[color]} · {cell_name(q, r)}"
            if reason:
                note += f" · {str(reason)[:20]}"
            surf = self.game.font_s.render(note, True, theme.TEXT_CLR)
            pill = pygame.Rect(16, top + 7, surf.get_width() + 36, 30)
            theme.rrect(screen, pill, theme.PANEL, 10)
            pygame.draw.rect(screen, theme.CHIP_EDGE, pill, 1, border_radius=10)
            pygame.draw.circle(screen, accent, (pill.x + 15, cy), 5)
            pygame.draw.circle(screen, self.game.renderer.CD[color], (pill.x + 15, cy), 5, 1)
            screen.blit(surf, surf.get_rect(midleft=(pill.x + 27, cy)))
        else:
            prompt = "复盘起点 · 按 → 或空格步进" if replay_mode else "红方先行，点击任意空位落子"
            self.blit(prompt, (20, cy), self.game.font_xs,
                      theme.DIM_CLR, anchor="midleft")

        shortcuts = (
            "← → 步进 · Tab 切局 · Esc 退出复盘"
            if replay_mode else
            "C 配色 · Ctrl+Z 悔棋 · Ctrl+S 保存 · F5 复盘 · F6 分析"
        )
        self.blit(shortcuts, (BOARD_W - 18, cy),
                  self.game.font_xs, theme.DIM_CLR, anchor="midright")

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

        # ---- 右栏：4 张模式卡片 ----
        right_x = divider_x + 42
        card_w = hero.right - right_x - 42
        self.blit("选择对战模式", (right_x, hero.y + 38),
                  self.game.font_m, theme.TEXT_CLR)
        self.blit("点击卡片或按数字键 1–4 立即开局", (right_x, hero.y + 72),
                  self.game.font_xs, theme.DIM_CLR)

        self.game.mode_buttons = []
        mouse = self.game._to_canvas(pygame.mouse.get_pos())
        y = hero.y + 114
        card_h = 84
        for index, mode in enumerate(sorted(GameMode)):
            rect = pygame.Rect(right_x, y, card_w, card_h)
            self.game.mode_buttons.append((rect, mode))
            a = ramp(220 + index * 70, 300)
            if not a:
                y += card_h + 16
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
            badge = pygame.Rect(24, 24, 40, 40)
            theme.rrect(card, badge, theme.GOLD if hover else theme.GOLD_SOFT, 10)
            num_color = theme.WHITE if hover else theme.GOLD_DEEP
            number = self.game.font_m.render(str(mode.value), True, num_color)
            card.blit(number, number.get_rect(center=badge.center))

            title = self.game.font_m.render(mode.label, True, theme.TEXT_CLR)
            card.blit(title, title.get_rect(midleft=(80, 34)))
            desc = self.game.font_xs.render(mode.description, True, theme.DIM_CLR)
            card.blit(desc, desc.get_rect(midleft=(80, 62)))

            arrow = self.game.font_m.render("→", True,
                                            theme.GOLD_DEEP if hover else theme.FAINT_CLR)
            card.blit(arrow, arrow.get_rect(midright=(card_w - 14, 48)))

            card.set_alpha(int(255 * a))
            offset = (1 - a) * 14 - (2 if hover else 0)
            screen.blit(card, (right_x - 8, y - 8 + offset))
            y += card_h + 16

    def draw_win_banner(self):
        game = self.game
        screen = game.screen
        screen.blit(theme.veil_surface(*screen.get_size(), alpha=196), (0, 0))
        elapsed = pygame.time.get_ticks() - (game.win_at or 0)
        self._draw_confetti(elapsed)

        winner = game.winner
        accent = game.renderer.main_color(winner)
        rect = pygame.Rect(0, 0, 520, 310)
        rect.center = (WINDOW_W // 2, WINDOW_H // 2 - 8)
        panel = theme.panel_surface(rect, accent)
        screen.blit(panel, (rect.x - 14, rect.y - 14))

        cx = rect.centerx
        medal_y = rect.y + 54
        pygame.draw.polygon(screen, accent, [
            (cx - 16, medal_y - 29), (cx - 5, medal_y - 10), (cx - 12, medal_y - 5)
        ])
        pygame.draw.polygon(screen, accent, [
            (cx + 16, medal_y - 29), (cx + 5, medal_y - 10), (cx + 12, medal_y - 5)
        ])
        pygame.draw.circle(screen, theme.GOLD_DEEP, (cx, medal_y), 17)
        pygame.draw.circle(screen, theme.GOLD, (cx, medal_y), 14)
        pygame.draw.polygon(screen, accent, hex_corners(cx, medal_y, 7))

        self.blit(f"第 {game.game_no} 局 · GAME OVER", (cx, rect.y + 88),
                  game.font_xs, theme.GOLD_DEEP, anchor="center")
        self._glow_text(f"{CNAMES[winner]}获胜", game.font_l, accent,
                        (cx, rect.y + 132))
        how = "连通了上下红色边界" if winner == RED else "连通了左右蓝色边界"
        who = game.player_label(game.player_of(winner))
        self.blit(f"{who} · {how}", (cx, rect.y + 174),
                  game.font_s, theme.TEXT_CLR, anchor="center")
        pygame.draw.line(screen, theme.CHIP_EDGE,
                         (cx - 160, rect.y + 202), (cx + 160, rect.y + 202))
        next_tip = (
            "点击或按空格进入下一局 · 双方交换红蓝"
            if game.game_no < 2 else
            "点击或按空格查看本场最终比分"
        )
        self.blit(next_tip, (cx, rect.y + 230), game.font_xs,
                  theme.DIM_CLR, anchor="center")
        p1, p2 = game.match_scores
        self.blit(f"当前比分  {p1} : {p2}", (cx, rect.y + 266),
                  game.font_xs, theme.GOLD_DEEP, anchor="center")

    def draw_match_end(self):
        game = self.game
        screen = game.screen
        screen.blit(theme.veil_surface(*screen.get_size(), alpha=202), (0, 0))
        rect = pygame.Rect(0, 0, 540, 326)
        rect.center = (WINDOW_W // 2, WINDOW_H // 2 - 8)
        panel = theme.panel_surface(rect, theme.GOLD_DEEP)
        screen.blit(panel, (rect.x - 14, rect.y - 14))

        cx = rect.centerx
        self._glow_text("本场结束", game.font_l, theme.TEXT_CLR,
                        (cx, rect.y + 60))
        p1, p2 = game.match_scores
        name1 = game.player_label(1)
        name2 = game.player_label(2)
        self.blit(f"{name1}   {p1}  :  {p2}   {name2}",
                  (cx, rect.y + 128), game.font_m,
                  theme.GOLD_DEEP, anchor="center")

        if p1 == p2:
            verdict = "两局 1 : 1 战平 · 单局无和棋，总分可平"
            verdict_color = theme.TEXT_CLR
        else:
            winner = 1 if p1 > p2 else 2
            verdict = f"{game.player_label(winner)} 本场获胜"
            verdict_color = theme.GOLD_DEEP
        self.blit(verdict, (cx, rect.y + 180), game.font_m,
                  verdict_color, anchor="center")
        pygame.draw.line(screen, theme.CHIP_EDGE,
                         (cx - 170, rect.y + 216), (cx + 170, rect.y + 216))
        self.blit("点击或按空格再来一场", (cx, rect.y + 248),
                  game.font_s, theme.TEXT_CLR, anchor="center")
        self.blit("Esc 退出", (cx, rect.y + 284),
                  game.font_xs, theme.DIM_CLR, anchor="center")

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
