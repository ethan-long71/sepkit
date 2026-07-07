"""通用小工具与共享常数。"""

from __future__ import annotations

# 各处防止除零 / log(0) 的统一下限。集中定义便于统一调参。
EPS = 1e-8


def to_decibels(ratio: float, eps: float = EPS) -> float:
    """把功率比转换为分贝：``10 * log10(ratio + eps)``。"""
    import math

    return 10.0 * math.log10(ratio + eps)
