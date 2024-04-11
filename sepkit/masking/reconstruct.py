"""由掩蔽重建源信号。

统一约定：实数（幅度）掩蔽复用混合谱的相位，复数掩蔽直接作用于复数谱。
两种情况都归结为 ``estimate_k = mask_k * mixture``。
"""

from __future__ import annotations

import numpy as np

from ..dsp.stft import istft
from ..exceptions import ShapeError
from ..typing import ComplexArray, FloatArray


def apply_mask(mixture: ComplexArray, mask: FloatArray | ComplexArray) -> ComplexArray:
    """把掩蔽作用到混合谱上，得到每个源的估计谱。

    Parameters
    ----------
    mixture:
        混合信号的复数 STFT，形状 ``(n_frames, n_freq)``。
    mask:
        掩蔽，形状 ``(n_src, n_frames, n_freq)``；实数掩蔽复用混合相位，
        复数掩蔽（cIRM）同时改写幅度与相位。
    """
    if mixture.ndim != 2:
        raise ShapeError(f"mixture must be 2-D, got shape {mixture.shape}")
    if mask.ndim != 3:
        raise ShapeError(f"mask must be 3-D (n_src, n_frames, n_freq), got {mask.shape}")
    if mask.shape[1:] != mixture.shape:
        raise ShapeError(f"mask frames/freq {mask.shape[1:]} != mixture {mixture.shape}")
    return mask * mixture[None, ...]


def reconstruct_waveforms(
    mixture: ComplexArray,
    mask: FloatArray | ComplexArray,
    *,
    n_fft: int | None = None,
    hop_length: int | None = None,
    window: str = "hann",
    length: int | None = None,
) -> FloatArray:
    """作用掩蔽并对每个源做逆 STFT，返回 ``(n_src, n_samples)`` 波形。"""
    estimates = apply_mask(mixture, mask)
    waveforms = [
        istft(est, n_fft=n_fft, hop_length=hop_length, window=window, length=length)
        for est in estimates
    ]
    return np.stack(waveforms, axis=0)
