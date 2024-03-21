"""理想时频掩蔽（oracle masks）。

所有掩蔽都以“已知各源的复数 STFT”为前提计算，属于评估用的理想上界
（oracle）。约定输入形状为 ``(n_src, n_frames, n_freq)`` 的复数数组，
返回同形状的掩蔽。

参考
----
- Wang & Chen, "Supervised Speech Separation Based on Deep Learning: An
  Overview", 2018（IBM/IRM/PSM 的标准定义）。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError
from ..typing import ComplexArray, FloatArray

_EPS = 1e-8


def _check_sources(sources: ComplexArray) -> None:
    if sources.ndim != 3:
        raise ShapeError(
            f"expected sources with shape (n_src, n_frames, n_freq), got {sources.shape}"
        )


def ideal_binary_mask(sources: ComplexArray) -> FloatArray:
    """理想二值掩蔽（IBM）。

    每个时频点仅分配给幅度最大的源，其余源取 0。
    """
    _check_sources(sources)
    mags = np.abs(sources)
    winners = np.argmax(mags, axis=0)
    n_src = sources.shape[0]
    mask = np.zeros_like(mags)
    for k in range(n_src):
        mask[k] = (winners == k).astype(mags.dtype)
    return mask


def ideal_ratio_mask(sources: ComplexArray) -> FloatArray:
    """理想比值掩蔽（IRM）。

    每个源的掩蔽为其幅度占所有源幅度之和的比例：
    ``|S_k| / (sum_j |S_j| + eps)``。掩蔽之和恒为 1（能量守恒的软划分）。
    """
    _check_sources(sources)
    mags = np.abs(sources)
    denom = mags.sum(axis=0, keepdims=True) + _EPS
    return mags / denom


def wiener_mask(sources: ComplexArray) -> FloatArray:
    """维纳型掩蔽（功率比）。

    ``|S_k|^2 / (sum_j |S_j|^2 + eps)``。相比 IRM 更强调能量占优的源，
    是最小均方误差意义下的软掩蔽。
    """
    _check_sources(sources)
    power = np.abs(sources) ** 2
    denom = power.sum(axis=0, keepdims=True) + _EPS
    return power / denom
