"""离线信号合成：正弦、谐波、扫频与噪声。

用于在没有任何外部数据集的情况下构造可复现的多说话人分离实验。所有函数
都接受显式的随机数发生器或随机种子，保证结果可复现。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ConfigError
from ..typing import FloatArray


def _time_axis(duration: float, sample_rate: int) -> FloatArray:
    if duration <= 0:
        raise ConfigError("duration must be positive")
    n = int(round(duration * sample_rate))
    return np.arange(n, dtype=np.float64) / sample_rate


def tone(
    freq: float,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> FloatArray:
    """生成单频正弦音。"""
    t = _time_axis(duration, sample_rate)
    return amplitude * np.sin(2.0 * np.pi * freq * t + phase)


def white_noise(
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 1.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> FloatArray:
    """生成白噪声。"""
    if rng is None:
        rng = np.random.default_rng(seed)
    n = int(round(duration * sample_rate))
    return amplitude * rng.standard_normal(n)


def chirp(
    f0: float,
    f1: float,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 1.0,
) -> FloatArray:
    """线性扫频信号，瞬时频率从 ``f0`` 线性变到 ``f1``。"""
    t = _time_axis(duration, sample_rate)
    k = (f1 - f0) / duration
    phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t**2)
    return amplitude * np.sin(phase)


def harmonic(
    fundamental: float,
    n_harmonics: int,
    duration: float,
    sample_rate: int = 16000,
    amplitude: float = 1.0,
    decay: float = 0.7,
) -> FloatArray:
    """谐波复合音：基频加若干按 ``decay`` 幂次衰减的谐波。

    可作为“类语音”的可控替身：不同基频对应不同“说话人”。
    """
    if n_harmonics < 1:
        raise ConfigError("n_harmonics must be >= 1")
    t = _time_axis(duration, sample_rate)
    out = np.zeros_like(t)
    for h in range(1, n_harmonics + 1):
        out += (decay ** (h - 1)) * np.sin(2.0 * np.pi * fundamental * h * t)
    peak = np.max(np.abs(out))
    if peak > 0:
        out = out / peak
    return amplitude * out
