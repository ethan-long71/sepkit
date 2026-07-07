"""BSS_EVAL 风格的 SDR / SIR / SAR 分解。

按 Vincent et al., "Performance Measurement in Blind Audio Source
Separation", IEEE TASLP 2006 的思路，把估计信号 ``s_hat`` 正交分解为：

    s_hat = s_target + e_interf + e_artif

- ``s_target``：估计在目标源上的投影；
- ``e_interf``：在其它源张成子空间中的剩余（干扰）；
- ``e_artif``：无法由任何源解释的部分（人工痕迹 / 噪声）。

由此定义（分贝）：

    SDR = 10 log10( ||s_target||^2 / ||e_interf + e_artif||^2 )
    SIR = 10 log10( ||s_target||^2 / ||e_interf||^2 )
    SAR = 10 log10( ||s_target + e_interf||^2 / ||e_artif||^2 )

这里采用无失真滤波器长度（filter length = 1）的简化版本，等价于把估计
投影到各参考源张成的线性子空间上——足以作为离线评估的可复现实现。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray

_EPS = 1e-10


@dataclass(frozen=True)
class BSSMetrics:
    """一次分解得到的三项指标（分贝）。"""

    sdr: float
    sir: float
    sar: float


def _project(target: FloatArray, basis: FloatArray) -> FloatArray:
    """把 ``target`` 投影到 ``basis`` 的行向量张成的子空间上。"""
    # 最小二乘：basis^T @ coef ≈ target。
    gram = basis @ basis.T
    rhs = basis @ target
    coef = np.linalg.solve(gram + _EPS * np.eye(gram.shape[0]), rhs)
    return coef @ basis


def bss_eval_sources(estimate: FloatArray, references: FloatArray) -> BSSMetrics:
    """计算单个估计相对一组参考源的 SDR/SIR/SAR。

    Parameters
    ----------
    estimate:
        一维估计信号。``references[0]`` 视为其对应的目标源。
    references:
        形状 ``(n_src, n_samples)``，第 0 行为目标源，其余为干扰源。
    """
    est = np.asarray(estimate, dtype=np.float64)
    refs = np.asarray(references, dtype=np.float64)
    if refs.ndim != 2:
        raise ShapeError(f"references must be 2-D (n_src, n_samples), got {refs.shape}")
    if est.shape[0] != refs.shape[1]:
        raise ShapeError(f"length mismatch: estimate {est.shape} vs references {refs.shape}")

    target = refs[0]
    # s_target：投影到目标源方向。
    s_target = _project(est, target[None, :])
    # 投影到全部源子空间，得到 target + interference。
    s_all = _project(est, refs)
    e_interf = s_all - s_target
    e_artif = est - s_all

    def _db(num: float, den: float) -> float:
        return float(10.0 * np.log10((num + _EPS) / (den + _EPS)))

    e_target = float(np.dot(s_target, s_target))
    i_energy = float(np.dot(e_interf, e_interf))
    a_energy = float(np.dot(e_artif, e_artif))

    sdr = _db(e_target, i_energy + a_energy)
    sir = _db(e_target, i_energy)
    sar = _db(e_target + i_energy, a_energy)
    return BSSMetrics(sdr=sdr, sir=sir, sar=sar)
