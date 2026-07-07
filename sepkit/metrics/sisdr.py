"""尺度不变信号失真比（SI-SDR）及相关指标。

定义（Le Roux et al., "SDR - half-baked or well done?", 2019）
------------------------------------------------------------------
先对估计与参考去均值，再把估计投影到参考方向上：

    alpha       = <est, ref> / <ref, ref>
    s_target    = alpha * ref
    e_noise     = est - s_target
    SI-SDR      = 10 * log10( ||s_target||^2 / ||e_noise||^2 )

该指标对估计的整体缩放不敏感，是语音分离的主流评价指标。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray

_EPS = 1e-8


def _as_1d_pair(estimate: FloatArray, reference: FloatArray) -> tuple[FloatArray, FloatArray]:
    est = np.asarray(estimate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if est.shape != ref.shape:
        raise ShapeError(f"estimate/reference shape mismatch: {est.shape} vs {ref.shape}")
    if est.ndim != 1:
        raise ShapeError(f"expected 1-D signals, got shape {est.shape}")
    return est, ref


def si_sdr(estimate: FloatArray, reference: FloatArray) -> float:
    """单对信号的 SI-SDR（分贝）。"""
    est, ref = _as_1d_pair(estimate, reference)
    est = est - est.mean()
    ref = ref - ref.mean()
    ref_energy = float(np.dot(ref, ref))
    # 参考近似为静音时投影无意义，退化为纯误差能量比，避免 0/0。
    if ref_energy <= _EPS:
        return float("nan")
    alpha = float(np.dot(est, ref) / (ref_energy + _EPS))
    s_target = alpha * ref
    e_noise = est - s_target
    ratio = np.dot(s_target, s_target) / (np.dot(e_noise, e_noise) + _EPS)
    return float(10.0 * np.log10(ratio + _EPS))


def si_sdr_improvement(estimate: FloatArray, reference: FloatArray, mixture: FloatArray) -> float:
    """SI-SDRi：分离后相对于直接使用混合信号的 SI-SDR 增益（分贝）。

    ``SI-SDRi = SI-SDR(estimate, reference) - SI-SDR(mixture, reference)``。
    """
    return si_sdr(estimate, reference) - si_sdr(mixture, reference)


def snr(estimate: FloatArray, reference: FloatArray) -> float:
    """尺度相关的信噪比（分贝）。

    与 SI-SDR 不同，这里不做最优缩放，误差直接取 ``reference - estimate``，
    因此会惩罚整体幅度不匹配：

        SNR = 10 * log10( ||ref||^2 / ||ref - est||^2 )
    """
    est, ref = _as_1d_pair(estimate, reference)
    est = est - est.mean()
    ref = ref - ref.mean()
    noise = ref - est
    ratio = np.dot(ref, ref) / (np.dot(noise, noise) + _EPS)
    return float(10.0 * np.log10(ratio + _EPS))
