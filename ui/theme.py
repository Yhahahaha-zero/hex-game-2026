# -*- coding: utf-8 -*-
"""统一暖砂温木视觉主题、调色板与可复用的 Pygame 绘制辅助。"""
import random

import pygame

from hex_board import BLUE, RED


# 暖砂温木主题（高辨识度暖色系）
INK_TOP = (248, 241, 230)
INK_BOT = (233, 221, 203)
BG = INK_TOP
PANEL = (253, 249, 241)
PANEL_EDGE = (212, 196, 173)
PANEL_HI = (255, 253, 248)
BAR = (250, 244, 234)
BAR_LINE = (218, 203, 182)
CHIP = (242, 233, 218)
CHIP_EDGE = (212, 196, 173)

SIDE_BG = (242, 233, 219)
SIDE_CARD = (253, 248, 239)
SIDE_ALT = (247, 239, 227)
SIDE_LINE = (212, 196, 173)
SIDE_BUTTON = (237, 226, 209)
SIDE_BUTTON_HOVER = (227, 212, 191)
SIDE_BUTTON_ACTIVE = (244, 228, 196)

CELL_A = (245, 236, 220)
CELL_B = (238, 227, 208)
CELL_HI = (253, 248, 239)
CELL_LO = (216, 202, 180)
CELL_EDGE = (198, 182, 158)

GOLD = (216, 160, 68)
GOLD_DEEP = (176, 120, 40)
GOLD_SOFT = (244, 229, 198)
WHITE = (255, 255, 255)
TEXT_CLR = (66, 52, 40)
DIM_CLR = (132, 114, 96)
FAINT_CLR = (172, 156, 138)
SAGE = (138, 158, 126)

# 标准红蓝（朱砂暖红 vs 靛青石蓝，与暖砂底格保持高 RGB 对比度）
RED_CLR = (214, 82, 68)
RED_LIGHT = (240, 134, 118)
RED_DARK = (156, 48, 40)
BLUE_CLR = (64, 118, 168)
BLUE_LIGHT = (116, 166, 212)
BLUE_DARK = (38, 76, 116)

# 色盲友好配色（琥珀暖橙 + 深海青蓝，叠加圆环/圆点形状双编码）
CB_ORANGE = (224, 118, 42)
CB_ORANGE_LIGHT = (244, 166, 102)
CB_ORANGE_DARK = (168, 80, 24)
CB_TEAL = (42, 136, 152)
CB_TEAL_LIGHT = (102, 182, 196)
CB_TEAL_DARK = (26, 92, 108)

LABEL_RED = (188, 78, 66)
LABEL_BLUE = (62, 108, 152)

PAL_STD = {
    RED: (RED_CLR, RED_LIGHT, RED_DARK),
    BLUE: (BLUE_CLR, BLUE_LIGHT, BLUE_DARK),
}
PAL_CB = {
    RED: (CB_ORANGE, CB_ORANGE_LIGHT, CB_ORANGE_DARK),
    BLUE: (CB_TEAL, CB_TEAL_LIGHT, CB_TEAL_DARK),
}
LABEL_STD = {RED: LABEL_RED, BLUE: LABEL_BLUE}
LABEL_CB = {RED: (196, 102, 38), BLUE: (44, 124, 138)}
PIECE_COLORS = {RED: RED_CLR, BLUE: BLUE_CLR}


def get_palette(colorblind=False):
    """返回当前主题下红蓝双方的主色、亮色、深色和标签色。"""
    source = PAL_CB if colorblind else PAL_STD
    return {
        "main": {color: source[color][0] for color in (RED, BLUE)},
        "light": {color: source[color][1] for color in (RED, BLUE)},
        "dark": {color: source[color][2] for color in (RED, BLUE)},
        "label": dict(LABEL_CB if colorblind else LABEL_STD),
    }


def lerp_color(color_a, color_b, amount):
    """按 amount 在线性 RGB 空间插值。"""
    amount = max(0.0, min(1.0, float(amount)))
    return tuple(
        int(round(a + (b - a) * amount))
        for a, b in zip(color_a, color_b)
    )


def ease_out_back(value):
    """带回弹的缓出曲线，用于落子动画。"""
    value = max(0.0, min(1.0, float(value)))
    c1 = 1.70158
    return 1 + (c1 + 1) * (value - 1) ** 3 + c1 * (value - 1) ** 2


def radial_sprite(size, color, max_alpha):
    """创建中心亮、边缘透明的柔光贴图。"""
    size = max(2, int(size))
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    center = size / 2
    for radius in range(int(center), 0, -1):
        alpha = int(max_alpha * (1 - radius / center) ** 1.6)
        pygame.draw.circle(surface, (*color, alpha), (center, center), radius)
    return surface


def edge_shade_surf(width, height, max_alpha=24, depth=70):
    """创建只在窗口边缘生效的渐隐压暗层。"""
    width, height = max(1, int(width)), max(1, int(height))
    depth = max(2, min(int(depth), width // 2, height // 2))
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    strip = pygame.Surface((1, depth), pygame.SRCALPHA)
    for index in range(depth):
        alpha = int(max_alpha * (1 - index / (depth - 1)) ** 2.0)
        strip.set_at((0, index), (112, 92, 68, alpha))
    top = pygame.transform.smoothscale(strip, (width, depth))
    surface.blit(top, (0, 0))
    surface.blit(pygame.transform.flip(top, False, True), (0, height - depth))
    side = pygame.transform.rotate(
        pygame.transform.smoothscale(strip, (height, depth)), -90
    )
    surface.blit(pygame.transform.flip(side, True, False), (0, 0))
    surface.blit(side, (width - depth, 0))
    return surface


def rrect(surface, rect, color, radius, width=0):
    """圆角矩形简写。"""
    pygame.draw.rect(surface, color, rect, width, border_radius=int(radius))


def veil_surface(width, height, color=INK_TOP, alpha=208):
    """创建整页半透明纱罩。"""
    surface = pygame.Surface((int(width), int(height)), pygame.SRCALPHA)
    surface.fill((*color, int(alpha)))
    return surface


def panel_surface(rect, accent, fill=PANEL, radius=16):
    """生成带外晕、描边和受光边的覆盖层面板。"""
    width, height = rect.w + 28, rect.h + 28
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    for pad, alpha in ((12, 20), (8, 34), (4, 54)):
        pygame.draw.rect(
            surface,
            (*accent, alpha),
            pygame.Rect(
                14 - pad,
                14 - pad,
                rect.w + pad * 2,
                rect.h + pad * 2,
            ),
            2,
            border_radius=radius + pad,
        )
    body = pygame.Rect(14, 14, rect.w, rect.h)
    rrect(surface, body, (*fill, 248), radius)
    rrect(surface, body, (*accent, 255), radius, 2)
    return surface


def grain_surface(width, height, alpha=9, seed=20261025):
    """生成低对比度暖纸颗粒，使用固定种子保证截图稳定。"""
    width, height = max(1, int(width)), max(1, int(height))
    small_w, small_h = max(1, width // 2), max(1, height // 2)
    rng = random.Random(seed)
    surface = pygame.Surface((small_w, small_h))
    for y in range(small_h):
        for x in range(small_w):
            value = rng.randrange(190, 256)
            surface.set_at((x, y), (value, value - 4, value - 10))
    surface = pygame.transform.smoothscale(surface, (width, height))
    surface.set_alpha(alpha)
    return surface
