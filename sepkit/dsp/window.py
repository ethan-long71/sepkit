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


def overlap_add_envelope(window: FloatArray, hop_length: int, n_frames: int) -> FloatArray:
    """计算把 ``window`` 每隔 ``hop_length`` 叠加 ``n_frames`` 次得到的包络。

    该包络正是重叠相加重建时每个样本被累加的窗能量，用于归一化，
    也用于判断是否满足常数重叠相加（COLA）条件。
    """
    length = window.shape[0]
    total = (n_frames - 1) * hop_length + length
    envelope = np.zeros(total, dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_length
        envelope[start : start + length] += window
    return envelope


def check_cola(window: FloatArray, hop_length: int, tol: float = 1e-6) -> bool:
    """判断 ``(window, hop_length)`` 是否（近似）满足 COLA 条件。

    只检查远离边界的中段包络是否接近常数，从而保证平方窗重叠相加
    可以做到无损重建。
    """
    length = window.shape[0]
    if hop_length <= 0 or hop_length > length:
        return False
    n_frames = 2 * (length // hop_length) + 2
    envelope = overlap_add_envelope(window, hop_length, n_frames)
    # 只看两端各留一个窗长之后的稳定区间。
    core = envelope[length : envelope.shape[0] - length]
    if core.size == 0:
        return False
    return bool(np.ptp(core) <= tol * np.max(core))
