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
