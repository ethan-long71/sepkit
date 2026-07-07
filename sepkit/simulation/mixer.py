"""把多个源信号按目标信噪比混合成多说话人混合信号。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray

_EPS = 1e-12


@dataclass(frozen=True)
class Mixture:
    """一次混合的结果。

    Attributes
    ----------
    mixture:
        混合波形，形状 ``(n_samples,)``。
    sources:
        对齐后的各源波形，形状 ``(n_src, n_samples)``，其和等于 ``mixture``。
    """

    mixture: FloatArray
    sources: FloatArray


def _rms(x: FloatArray) -> float:
    return float(np.sqrt(np.mean(x**2) + _EPS))


def mix_sources(sources: FloatArray, snr_db: float | None = None) -> Mixture:
    """把 ``(n_src, n_samples)`` 的源相加为混合信号。

    Parameters
    ----------
    sources:
        源波形。第 0 行视为“目标”，其余为“干扰”。
    snr_db:
        目标源相对其余源之和的信噪比（分贝）。为 ``None`` 时直接相加，不缩放。
    """
    src = np.asarray(sources, dtype=np.float64)
    if src.ndim != 2:
        raise ShapeError(f"sources must be 2-D (n_src, n_samples), got {src.shape}")
    if src.shape[0] < 2:
        raise ShapeError("need at least two sources to mix")

    if snr_db is None:
        scaled = src
    else:
        target = src[0]
        interference = src[1:].sum(axis=0)
        # 缩放干扰使 RMS 比满足目标 SNR。
        gain = _rms(target) / (_rms(interference) + _EPS) / (10.0 ** (snr_db / 20.0))
        scaled = src.copy()
        scaled[1:] = src[1:] * gain

    mixture = scaled.sum(axis=0)
    return Mixture(mixture=mixture, sources=scaled)
