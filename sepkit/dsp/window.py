"""窗函数。

暂时只声明支持的窗类型，具体实现随后补齐。
"""

from __future__ import annotations

from ..typing import FloatArray

# 目前计划支持的窗，键为对外名称。
SUPPORTED_WINDOWS = ("hann", "hamming", "rect")


def get_window(name: str, length: int) -> FloatArray:  # pragma: no cover - stub
    """按名称生成长度为 ``length`` 的窗。"""
    # TODO: 实现具体窗函数
    raise NotImplementedError
