# -*- coding: utf-8 -*-
"""海克斯棋 AI 模块。"""


def create_ai_with_fallback(*args, **kwargs):
    from ai.neural_ai import create_ai_with_fallback as factory
    return factory(*args, **kwargs)


__all__ = ["create_ai_with_fallback"]
