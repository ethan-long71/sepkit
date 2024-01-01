"""窗函数。

提供分析窗，并保证与 :mod:`sepkit.dsp.stft` 中的重叠相加保持一致。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ConfigError
from ..typing import FloatArray

# 目前支持的窗，键为对外名称。
SUPPORTED_WINDOWS = ("hann", "hamming", "rect")


def hann(length: int) -> FloatArray:
    """周期性（periodic）Hann 窗，适合 STFT 的重叠相加。

    使用 ``sym=False`` 等价的周期定义：``0.5 - 0.5 * cos(2*pi*n/N)``。
    """
    n = np.arange(length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)


def hamming(length: int) -> FloatArray:
    """周期性 Hamming 窗：``0.54 - 0.46 * cos(2*pi*n/N)``。"""
    n = np.arange(length, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / length)


def rect(length: int) -> FloatArray:
    """矩形窗（全 1）。"""
    return np.ones(length, dtype=np.float64)


_WINDOW_FNS = {"hann": hann, "hamming": hamming, "rect": rect}


def get_window(name: str, length: int) -> FloatArray:
    """按名称生成长度为 ``length`` 的窗。

    Parameters
    ----------
    name:
        窗类型，见 :data:`SUPPORTED_WINDOWS`。
    length:
        窗长度（样本数），需为正整数。
    """
    if length <= 0:
        raise ConfigError(f"window length must be positive, got {length}")
    try:
        fn = _WINDOW_FNS[name]
    except KeyError as exc:
        raise ConfigError(
            f"unknown window '{name}', expected one of {SUPPORTED_WINDOWS}"
        ) from exc
    return fn(length)
