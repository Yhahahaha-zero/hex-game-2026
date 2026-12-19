# -*- coding: utf-8 -*-
"""Hex 尖顶六边形向右倾斜平行四边形棋盘几何、底板、棋子与动效绘制。"""
import math

import pygame

from hex_board import BLUE, COLS, EMPTY, RED, ROWS, cell_name
from ui import theme


SIZE = 27
SQ3 = math.sqrt(3.0)
BOARD_W = 880
WINDOW_H = 760
ORIGIN_X = 90.0
ORIGIN_Y = 188.0

# 兼容旧调用方的颜色名
BG = theme.BG
CELL_FILL = theme.CELL_A
CELL_LINE = theme.CELL_EDGE
RED_CLR = theme.RED_CLR
RED_DARK = theme.RED_DARK
BLUE_CLR = theme.BLUE_CLR
BLUE_DARK = theme.BLUE_DARK
GOLD = theme.GOLD
WHITE = theme.WHITE
TEXT_CLR = theme.TEXT_CLR
DIM_CLR = theme.DIM_CLR
PIECE_COLORS = dict(theme.PIECE_COLORS)


def hex_corners(cx, cy, size=SIZE):
    """返回尖顶六边形的六个顶点（索引 0..5：右上、右下、下顶、左下、左上、上顶）。"""
    return [
        (
            cx + size * math.cos(math.radians(60 * index - 30)),
            cy + size * math.sin(math.radians(60 * index - 30)),
        )
        for index in range(6)
    ]


def cell_center(q, r):
    """轴向坐标 ``(q, r)`` 转换为向右倾斜平行四边形棋盘的像素中心。"""
    return (
        ORIGIN_X + SQ3 * SIZE * (q + r * 0.5),
        ORIGIN_Y + 1.5 * SIZE * r,
    )


def pixel_to_hex(x, y):
    """像素坐标精确反算为尖顶六边形轴向坐标 ``(q, r)``。"""
    dx = (x - ORIGIN_X) / SIZE
    dy = (y - ORIGIN_Y) / SIZE
    qf = (SQ3 / 3.0) * dx - (1.0 / 3.0) * dy
    rf = (2.0 / 3.0) * dy
    sf = -qf - rf
    q, r, s = round(qf), round(rf), round(sf)
    dq, dr, ds = abs(q - qf), abs(r - rf), abs(s - sf)
    if dq > dr and dq > ds:
        q = -r - s
    elif dr > ds:
        r = -q - s
    return q, r


class BoardRenderer:
    """绘制棋盘、棋子、坐标、悬停提示、落子涟漪和胜利通路。"""

    def __init__(self, font_s, colorblind=False):
        self.font_s = font_s
        self.font_num = pygame.font.Font(None, 18)
        self.colorblind = bool(colorblind)
        self.CC = {}
        self.CL = {}
        self.CD = {}
        self.LBL = {}
        self._rebuild()

    def set_colorblind(self, enabled):
        """切换普通配色与色盲友好配色，并重建预渲染贴图。"""
        enabled = bool(enabled)
        if enabled == self.colorblind:
            return
        self.colorblind = enabled
        self._rebuild()

    def main_color(self, color):
        return self.CC.get(color, theme.WHITE)

    def _rebuild(self):
        palette = theme.get_palette(self.colorblind)
        self.CC = palette["main"]
        self.CL = palette["light"]
        self.CD = palette["dark"]
        self.LBL = palette["label"]
        self._build_sprites()
        self._build_static()

    def _build_sprites(self):
        self.piece_surf = {}
        self.ghost_surf = {}
        for color in (RED, BLUE):
            mark = None
            if self.colorblind:
                mark = "ring" if color == RED else "dot"
            sprite = self._make_piece(
                self.CC[color], self.CL[color], self.CD[color], mark
            )
            self.piece_surf[color] = sprite
            ghost = sprite.copy()
            ghost.set_alpha(120)
            self.ghost_surf[color] = ghost

        width = int(math.ceil(SQ3 * (SIZE + 1))) + 8
        height = 2 * (SIZE + 1) + 8
        glow = pygame.Surface((width, height), pygame.SRCALPHA)
        points = hex_corners(width / 2, height / 2, SIZE + 1)
        pygame.draw.polygon(glow, (255, 252, 244, 48), points)
        pygame.draw.polygon(glow, (*theme.GOLD_DEEP, 185), points, 2)
        self.hover_surf = glow
        self.win_glow = pygame.transform.smoothscale(
            theme.radial_sprite(72, (236, 188, 92), 130), (66, 66)
        )
        self._hl_layer = pygame.Surface((BOARD_W, WINDOW_H), pygame.SRCALPHA)
        self._fx_layer = pygame.Surface((BOARD_W, WINDOW_H), pygame.SRCALPHA)
        self._own_layer = pygame.Surface((BOARD_W, WINDOW_H), pygame.SRCALPHA)

    @staticmethod
    def _make_piece(base, light, dark, mark=None):
        """以 4 倍超采样预渲染带柔和投影与球面高光的棋子。"""
        scale = 4
        radius = 15 * scale
        pad = 9 * scale
        width = 2 * (radius + pad)
        surface = pygame.Surface((width, width), pygame.SRCALPHA)
        center = width / 2
        for shadow_radius, alpha in (
            (radius + 6 * scale, 20),
            (radius + 3 * scale, 36),
            (radius - scale, 54),
        ):
            rect = pygame.Rect(0, 0, shadow_radius * 2, int(shadow_radius * 1.45))
            rect.center = (center + scale, center + 10 * scale)
            pygame.draw.ellipse(surface, (104, 82, 58, alpha), rect)
        for current_radius in range(radius, 0, -1):
            ratio = current_radius / radius
            if ratio > 0.55:
                color = theme.lerp_color(dark, base, (1 - ratio) / 0.45)
            else:
                color = theme.lerp_color(base, light, (0.55 - ratio) / 0.55)
            offset = 0.48 * (radius - current_radius)
            pygame.draw.circle(
                surface,
                color,
                (center - offset * 0.8, center - offset),
                current_radius,
            )
        pygame.draw.circle(surface, dark, (center, center), radius, scale)
        if mark == "ring":
            pygame.draw.circle(
                surface,
                (255, 255, 255, 240),
                (center, center),
                int(radius * 0.42),
                2 * scale,
            )
        elif mark == "dot":
            pygame.draw.circle(
                surface,
                (255, 255, 255, 240),
                (center, center),
                int(radius * 0.24),
            )
        return pygame.transform.smoothscale(surface, (width // scale, width // scale))

    def _build_static(self):
        """预渲染暖砂背景、居中底板、平行四边形棋盘、红蓝边界条与行列坐标。"""
        surface = pygame.Surface((BOARD_W, WINDOW_H))
        for y in range(WINDOW_H):
            color = theme.lerp_color(theme.INK_TOP, theme.INK_BOT,
                                     y / max(1, WINDOW_H - 1))
            surface.fill(color, (0, y, BOARD_W, 1))

        top_light = pygame.transform.smoothscale(
            theme.radial_sprite(96, (255, 250, 238), 46),
            (BOARD_W * 2, 340),
        )
        surface.blit(top_light, (-BOARD_W // 2, -120))

        # 宽屏居中底板卡片（与顶栏 y=64 和底栏 y=716 均保留充足留白）
        board_rect = pygame.Rect(20, 102, BOARD_W - 40, 576)
        shadow = pygame.Surface((BOARD_W, WINDOW_H), pygame.SRCALPHA)
        for offset_y, shrink, alpha in ((3, 3, 22), (7, 1, 16), (12, -2, 10)):
            shadow_rect = board_rect.inflate(-shrink * 2, -shrink * 2)
            shadow_rect.y += offset_y
            theme.rrect(shadow, shadow_rect, (118, 94, 68, alpha), 18)
        surface.blit(shadow, (0, 0))
        theme.rrect(surface, board_rect, theme.PANEL, 18)
        pygame.draw.line(
            surface,
            theme.PANEL_HI,
            (board_rect.x + 16, board_rect.y + 1),
            (board_rect.right - 16, board_rect.y + 1),
        )
        pygame.draw.line(
            surface,
            (204, 188, 164),
            (board_rect.x + 16, board_rect.bottom - 2),
            (board_rect.right - 16, board_rect.bottom - 2),
        )
        pygame.draw.rect(surface, theme.PANEL_EDGE, board_rect, 1, border_radius=18)

        # 绘制 11×11 尖顶六边形格子
        cell_a = self._make_cell(theme.CELL_A)
        cell_b = self._make_cell(theme.CELL_B)
        for r in range(ROWS):
            for q in range(COLS):
                cx, cy = cell_center(q, r)
                cell = cell_a if (q + r) % 2 == 0 else cell_b
                surface.blit(
                    cell,
                    (cx - cell.get_width() / 2, cy - cell.get_height() / 2),
                )

        # 上下水平红方边界（r=0 顶边与 r=10 底边）
        for q in range(COLS):
            top_pts = hex_corners(*cell_center(q, 0))
            self._bar(surface, [top_pts[4], top_pts[5], top_pts[0]],
                      self.CD[RED], self.CC[RED], self.CL[RED])
            bot_pts = hex_corners(*cell_center(q, ROWS - 1))
            self._bar(surface, [bot_pts[1], bot_pts[2], bot_pts[3]],
                      self.CD[RED], self.CC[RED], self.CL[RED])

        # 左右向右倾斜蓝方边界（q=0 左边与 q=10 右边，角格整齐衔接不重叠）
        for r in range(ROWS):
            left_pts = hex_corners(*cell_center(0, r))
            left_seg = (
                [left_pts[4], left_pts[3]]
                if r == ROWS - 1 else
                [left_pts[4], left_pts[3], left_pts[2]]
            )
            self._bar(surface, left_seg,
                      self.CD[BLUE], self.CC[BLUE], self.CL[BLUE])

            right_pts = hex_corners(*cell_center(COLS - 1, r))
            right_seg = (
                [right_pts[0], right_pts[1]]
                if r == 0 else
                [right_pts[5], right_pts[0], right_pts[1]]
            )
            self._bar(surface, right_seg,
                      self.CD[BLUE], self.CC[BLUE], self.CL[BLUE])

        # 坐标标签：上下红边水平列标 A–K，左右蓝边斜向行标 1–11
        for q in range(COLS):
            letter = chr(65 + q)
            cx, cy = cell_center(q, 0)
            self._label(surface, letter, (cx, cy - SIZE - 18), self.LBL[RED])
            cx, cy = cell_center(q, ROWS - 1)
            self._label(surface, letter, (cx, cy + SIZE + 18), self.LBL[RED])

        half_w = SQ3 * SIZE / 2
        for r in range(ROWS):
            cx, cy = cell_center(0, r)
            self._label(surface, str(r + 1), (cx - half_w - 22, cy), self.LBL[BLUE])
            cx, cy = cell_center(COLS - 1, r)
            self._label(surface, str(r + 1), (cx + half_w + 22, cy), self.LBL[BLUE])

        surface.blit(theme.edge_shade_surf(BOARD_W, WINDOW_H), (0, 0))
        surface.blit(theme.grain_surface(BOARD_W, WINDOW_H), (0, 0))
        self.static_surface = surface

    @staticmethod
    def _make_cell(fill):
        width = int(math.ceil(SQ3 * SIZE)) + 4
        height = 2 * SIZE + 4
        surface = pygame.Surface((width, height), pygame.SRCALPHA)
        points = hex_corners(width / 2, height / 2)
        pygame.draw.polygon(surface, fill, points)
        pygame.draw.lines(
            surface, theme.CELL_HI, False,
            [points[3], points[4], points[5], points[0]], 2,
        )
        pygame.draw.lines(
            surface, theme.CELL_LO, False,
            [points[0], points[1], points[2], points[3]], 2,
        )
        pygame.draw.polygon(surface, theme.CELL_EDGE, points, 1)
        return surface

    @staticmethod
    def _bar(surface, points, dark, base, light):
        pygame.draw.lines(surface, dark, False, points, 9)
        for point in points:
            pygame.draw.circle(surface, dark, point, 4)
        pygame.draw.lines(surface, base, False, points, 5)
        for point in points:
            pygame.draw.circle(surface, base, point, 2)
        pygame.draw.lines(surface, light, False, points, 1)

    def _label(self, surface, text, position, color):
        shadow = self.font_s.render(text, True, (255, 252, 246))
        surface.blit(shadow, shadow.get_rect(center=(position[0] + 1, position[1] + 1)))
        rendered = self.font_s.render(text, True, color)
        surface.blit(rendered, rendered.get_rect(center=position))

    def draw(self, screen, board, hover=None, preview_color=None, win_path=None,
             last_move=None, can_hover=False, now_ms=None, last_move_at=None,
             win_started_at=None, ripples=(), target_cell=None, ownership=None,
             show_numbers=False, move_numbers=None, pv_moves=None,
             pv_start_color=None, eval_red_prob=None):
        """绘制完整棋盘；所有游戏状态均由调用方提供。"""
        now = pygame.time.get_ticks() if now_ms is None else int(now_ms)
        screen.blit(self.static_surface, (0, 0))
        if eval_red_prob is not None:
            self.draw_eval_bar(screen, eval_red_prob)
        if ownership is not None:
            self.draw_ownership_overlay(screen, board, ownership)
        show_hover = bool(
            can_hover and hover and board.in_range(*hover) and board.is_empty(*hover)
        )
        show_target = bool(
            can_hover and target_cell and board.in_range(*target_cell)
        )
        if show_hover and (not show_target or hover != target_cell):
            self.draw_hover_highlight(screen, hover, preview_color)
        if show_target and board.is_empty(*target_cell):
            self.draw_hover_highlight(screen, target_cell, preview_color)
        self.draw_pieces(screen, board, last_move, now, last_move_at)
        last_ready = True
        if last_move and last_move_at is not None:
            elapsed = now - int(last_move_at)
            if 0 <= elapsed < 220 and theme.ease_out_back(elapsed / 220) < 0.72:
                last_ready = False
        if show_numbers and move_numbers:
            self.draw_move_numbers(
                screen, board, move_numbers, last_move=last_move,
                skip_last=not last_ready,
            )
        if pv_moves:
            self.draw_pv_overlay(screen, board, pv_moves, pv_start_color)
        self.draw_ripples(screen, ripples, now)
        if last_ready:
            self.draw_last_marker(screen, last_move, show_numbers=bool(show_numbers and move_numbers))
        self.draw_win_highlight(screen, win_path, now, win_started_at)
        if show_target:
            self.draw_target_overlay(screen, board, target_cell, preview_color)
        elif show_hover:
            self.draw_hover_coord(screen, hover, preview_color, ownership=ownership)

    def draw_ownership_overlay(self, screen, board, ownership):
        """绘制神经网络领地归属热图：红色系表示红方归属概率高，蓝色系表示蓝方归属概率高。"""
        if ownership is None or len(ownership) < ROWS:
            return
        layer = self._own_layer
        layer.fill((0, 0, 0, 0))
        red_rgb = self.CC[RED]
        blue_rgb = self.CC[BLUE]
        for r in range(ROWS):
            row = ownership[r]
            if len(row) < COLS:
                continue
            for q in range(COLS):
                p_red = max(0.0, min(1.0, float(row[q])))
                delta = p_red - 0.5
                mag = abs(delta)
                if mag < 0.06:
                    continue
                strength = min(1.0, mag * 2.0)
                occupied = board.grid[r][q] != EMPTY
                alpha = int((56 if occupied else 124) * strength)
                if alpha <= 0:
                    continue
                rgb = red_rgb if delta > 0.0 else blue_rgb
                cx, cy = cell_center(q, r)
                pygame.draw.polygon(
                    layer,
                    (*rgb, alpha),
                    hex_corners(cx, cy, SIZE - 3),
                )
        screen.blit(layer, (0, 0))
        # 棋盘卡左下角绘制精简领地热图图例（不遮挡棋盘与坐标）
        legend = pygame.Rect(34, 642, 184, 24)
        theme.rrect(screen, legend, theme.PANEL, 7)
        pygame.draw.rect(screen, theme.CHIP_EDGE, legend, 1, border_radius=7)
        pygame.draw.circle(screen, red_rgb, (legend.x + 14, legend.centery), 5)
        t_r = self.font_s.render("红方领地", True, theme.TEXT_CLR)
        t_r = pygame.transform.smoothscale(
            t_r, (max(1, int(t_r.get_width() * 0.78)), max(1, int(t_r.get_height() * 0.78)))
        )
        screen.blit(t_r, t_r.get_rect(midleft=(legend.x + 24, legend.centery)))
        pygame.draw.circle(screen, blue_rgb, (legend.x + 104, legend.centery), 5)
        t_b = self.font_s.render("蓝方领地", True, theme.TEXT_CLR)
        t_b = pygame.transform.smoothscale(
            t_b, (max(1, int(t_b.get_width() * 0.78)), max(1, int(t_b.get_height() * 0.78)))
        )
        screen.blit(t_b, t_b.get_rect(midleft=(legend.x + 114, legend.centery)))

    def draw_eval_bar(self, screen, eval_red_prob):
        """在棋盘卡左侧外缘绘制直观的红蓝胜率对比条（Evaluation Bar）。"""
        p_red = max(0.03, min(0.97, float(eval_red_prob)))
        bar = pygame.Rect(6, 114, 8, 552)
        theme.rrect(screen, bar, self.CC[BLUE], 4)
        red_h = max(4, int(round(bar.h * p_red)))
        red_rect = pygame.Rect(bar.x, bar.y, bar.w, red_h)
        theme.rrect(screen, red_rect, self.CC[RED], 4)
        pygame.draw.rect(screen, theme.PANEL_EDGE, bar, 1, border_radius=4)
        mid_y = bar.y + bar.h // 2
        pygame.draw.line(screen, theme.GOLD, (bar.x - 1, mid_y), (bar.right, mid_y), 2)

    def draw_move_numbers(self, screen, board, move_numbers, last_move=None, skip_last=False):
        """在已落棋子中央绘制清晰的手数编号（按 N 键切换）。"""
        last_xy = last_move[:2] if (last_move and len(last_move) >= 2) else None
        for (q, r), num in move_numbers.items():
            if not board.in_range(q, r) or board.grid[r][q] == EMPTY:
                continue
            if skip_last and (q, r) == last_xy:
                continue
            cx, cy = cell_center(q, r)
            label = str(num)
            is_last = (q, r) == last_xy
            fg = theme.GOLD if is_last else theme.WHITE
            sh = self.font_num.render(label, True, (42, 30, 18))
            tx = self.font_num.render(label, True, fg)
            screen.blit(sh, sh.get_rect(center=(cx + 1, cy + 1)))
            screen.blit(tx, tx.get_rect(center=(cx, cy)))

    def draw_pv_overlay(self, screen, board, pv_moves, start_color=None):
        """在棋盘空位上以半透明编号徽标预演 AI 主变（按 V 键切换）。"""
        valid = [
            (q, r) for q, r in pv_moves[:6]
            if board.in_range(q, r) and board.is_empty(q, r)
        ]
        if not valid:
            return
        layer = self._own_layer
        layer.fill((0, 0, 0, 0))
        centers = [cell_center(q, r) for q, r in valid]
        if len(centers) >= 2:
            pygame.draw.lines(layer, (*theme.GOLD_DEEP, 150), False, centers, 2)
        cur = start_color if start_color in (RED, BLUE) else RED
        for idx, (cx, cy) in enumerate(centers, 1):
            rgb = self.CC[cur]
            pygame.draw.circle(layer, (*rgb, 168), (int(cx), int(cy)), 12)
            pygame.draw.circle(layer, (*theme.WHITE, 235), (int(cx), int(cy)), 12, 2)
            txt = self.font_num.render(str(idx), True, theme.WHITE)
            layer.blit(txt, txt.get_rect(center=(cx, cy)))
            cur = BLUE if cur == RED else RED
        screen.blit(layer, (0, 0))

    def draw_pieces(self, screen, board, last_move=None, now_ms=0, last_move_at=None):
        animation = None
        if last_move and last_move_at is not None:
            elapsed = now_ms - int(last_move_at)
            if 0 <= elapsed < 220:
                animation = (
                    last_move[0],
                    last_move[1],
                    theme.ease_out_back(elapsed / 220),
                )
        for r in range(ROWS):
            for q in range(COLS):
                value = board.grid[r][q]
                if value == EMPTY:
                    continue
                sprite = self.piece_surf[value]
                if animation and (q, r) == animation[:2]:
                    scale = max(0.08, animation[2])
                    sprite = pygame.transform.smoothscale(
                        sprite,
                        (
                            max(2, int(sprite.get_width() * scale)),
                            max(2, int(sprite.get_height() * scale)),
                        ),
                    )
                cx, cy = cell_center(q, r)
                screen.blit(
                    sprite,
                    (cx - sprite.get_width() / 2, cy - sprite.get_height() / 2),
                )

    def draw_hover_highlight(self, screen, hover, preview_color=None):
        cx, cy = cell_center(*hover)
        self.hover_surf.set_alpha(int(175 + 55 * self._pulse()))
        screen.blit(
            self.hover_surf,
            (cx - self.hover_surf.get_width() / 2,
             cy - self.hover_surf.get_height() / 2),
        )
        if preview_color in self.ghost_surf:
            ghost = self.ghost_surf[preview_color]
            screen.blit(
                ghost,
                (cx - ghost.get_width() / 2, cy - ghost.get_height() / 2),
            )

    def draw_hover_coord(self, screen, hover, preview_color=None, ownership=None):
        """在悬停格附近绘制先纵后横坐标提示（如 6F），支持角格双边与热图归属概率提示。"""
        cx, cy = cell_center(*hover)
        q, r = hover
        label = cell_name(q, r)
        if q in (0, COLS - 1) and r in (0, ROWS - 1):
            label += " · 双边角格"
        if ownership is not None and 0 <= r < len(ownership) and 0 <= q < len(ownership[r]):
            p_red = max(0.0, min(1.0, float(ownership[r][q])))
            if p_red >= 0.5:
                label += f" · 红{int(round(p_red * 100))}%"
            else:
                label += f" · 蓝{int(round((1.0 - p_red) * 100))}%"
        accent = self.main_color(preview_color) if preview_color in self.CC else theme.GOLD_DEEP
        text_surf = self.font_s.render(label, True, theme.TEXT_CLR)
        pad_x, pad_y = 9, 3
        badge_w = text_surf.get_width() + pad_x * 2
        badge_h = text_surf.get_height() + pad_y * 2
        bx = max(24 + badge_w / 2, min(BOARD_W - 24 - badge_w / 2, cx))
        by = cy + SIZE + 18 if r == 0 else cy - SIZE - 16
        if by - badge_h / 2 < 164:
            by = cy + SIZE + 18
        rect = pygame.Rect(0, 0, badge_w, badge_h)
        rect.center = (int(round(bx)), int(round(by)))
        theme.rrect(screen, rect, theme.PANEL, 8)
        pygame.draw.rect(screen, accent, rect, 1, border_radius=8)
        screen.blit(text_surf, text_surf.get_rect(center=rect.center))

    def draw_target_overlay(self, screen, board, target_cell, preview_color=None):
        """在键盘直录坐标的预瞄格上绘制醒目瞄准环与确认提示，防止比赛误录。"""
        cx, cy = cell_center(*target_cell)
        occupied = not board.is_empty(*target_cell)
        ring_color = (196, 56, 48) if occupied else theme.GOLD_DEEP
        outer_pts = hex_corners(cx, cy, SIZE - 1)
        pygame.draw.polygon(screen, ring_color, outer_pts, 3)
        if not occupied:
            inner_pts = hex_corners(cx, cy, SIZE - 5)
            pygame.draw.polygon(screen, theme.GOLD, inner_pts, 1)

        label = (
            f"{cell_name(*target_cell)} 已有棋子"
            if occupied else
            f"落子 {cell_name(*target_cell)} · Enter"
        )
        text_surf = self.font_s.render(label, True, theme.WHITE if occupied else theme.TEXT_CLR)
        pad_x, pad_y = 10, 4
        badge_w = text_surf.get_width() + pad_x * 2
        badge_h = text_surf.get_height() + pad_y * 2
        bx = max(24 + badge_w / 2, min(BOARD_W - 24 - badge_w / 2, cx))
        by = cy + SIZE + 18 if target_cell[1] == 0 else cy - SIZE - 18
        if by - badge_h / 2 < 164:
            by = cy + SIZE + 18
        rect = pygame.Rect(0, 0, badge_w, badge_h)
        rect.center = (int(round(bx)), int(round(by)))
        bg = (196, 56, 48) if occupied else theme.GOLD_SOFT
        theme.rrect(screen, rect, bg, 8)
        pygame.draw.rect(screen, ring_color, rect, 2, border_radius=8)
        screen.blit(text_surf, text_surf.get_rect(center=rect.center))

    def draw_ripples(self, screen, ripples, now_ms):
        if not ripples:
            return
        layer = self._fx_layer
        layer.fill((0, 0, 0, 0))
        for q, r, color, started_at in ripples:
            if color not in self.CC:
                continue
            age = now_ms - int(started_at)
            if age < 0 or age > 640:
                continue
            cx, cy = cell_center(q, r)
            if age < 200:
                alpha = int(48 * (1 - age / 200))
                pygame.draw.polygon(
                    layer,
                    (*self.CL[color], alpha),
                    hex_corners(cx, cy, SIZE - 2),
                )
            for delay, width in ((0, 3), (90, 2)):
                ripple_age = age - delay
                if not 0 <= ripple_age <= 540:
                    continue
                progress = ripple_age / 540
                eased = 1 - (1 - progress) ** 2
                alpha = int(150 * (1 - progress))
                pygame.draw.polygon(
                    layer,
                    (*self.CC[color], alpha),
                    hex_corners(cx, cy, 15 + eased * 32),
                    max(1, int(round(width * (1 - progress)))),
                )
        screen.blit(layer, (0, 0))

    def draw_win_highlight(self, screen, win_path, now_ms=0, win_started_at=None):
        if not win_path:
            return
        cells = list(win_path)
        centers = [cell_center(q, r) for q, r in cells]
        count = len(centers)
        step = 70
        elapsed = 10 ** 9 if win_started_at is None else now_ms - int(win_started_at)
        layer = self._hl_layer
        layer.fill((0, 0, 0, 0))
        half = self.win_glow.get_width() / 2

        if elapsed < step * max(0, count - 1) + 260:
            lit = []
            for index, center in enumerate(centers):
                local = elapsed - index * step
                if local < 0:
                    break
                lit.append((center, min(1.0, local / 200)))
            points = [center for center, amount in lit if amount > 0.25]
            if len(points) > 1:
                pygame.draw.lines(layer, (*theme.GOLD_DEEP, 220), False, points, 7)
                for point in points:
                    pygame.draw.circle(layer, (*theme.GOLD_DEEP, 220), point, 3)
                pygame.draw.lines(layer, (*theme.GOLD, 255), False, points, 3)
            for center, amount in lit:
                self.win_glow.set_alpha(int(130 * amount))
                layer.blit(self.win_glow, (center[0] - half, center[1] - half))
                if amount > 0.4:
                    pygame.draw.circle(
                        layer,
                        (*theme.GOLD, int(255 * amount)),
                        center,
                        int(18 * amount) + 5,
                        2,
                    )
        else:
            pulse = self._pulse()
            self.win_glow.set_alpha(int(70 + 60 * pulse))
            for center in centers:
                layer.blit(self.win_glow, (center[0] - half, center[1] - half))
            if count > 1:
                pygame.draw.lines(layer, (*theme.GOLD_DEEP, 220), False, centers, 7)
                for point in centers:
                    pygame.draw.circle(layer, (*theme.GOLD_DEEP, 220), point, 3)
                pygame.draw.lines(layer, (*theme.GOLD, 255), False, centers, 3)
            ring_radius = 14 + int(2 * pulse)
            for center in centers:
                pygame.draw.circle(
                    layer, (*theme.GOLD, 255), center, ring_radius + 5, 2
                )
            spark_index = int(max(0, elapsed - step * count) / 55) % count
            self.win_glow.set_alpha(200)
            spark = centers[spark_index]
            layer.blit(self.win_glow, (spark[0] - half, spark[1] - half))
        screen.blit(layer, (0, 0))

    @staticmethod
    def draw_last_marker(screen, last_move, show_numbers=False):
        if not last_move or len(last_move) < 2:
            return
        q, r = last_move[:2]
        cx, cy = cell_center(q, r)
        pulse = BoardRenderer._pulse()
        ring_r = 16 + int(round(pulse * 2.0))
        pygame.draw.circle(screen, theme.GOLD_DEEP, (int(cx), int(cy)), ring_r + 1, 2)
        pygame.draw.circle(screen, theme.GOLD, (int(cx), int(cy)), ring_r, 2)
        if not show_numbers:
            pygame.draw.circle(screen, (112, 82, 42), (cx, cy), 5)
            pygame.draw.circle(screen, theme.GOLD, (cx, cy), 3)

    @staticmethod
    def _pulse():
        return 0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.004)
