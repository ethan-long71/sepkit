"""短时傅里叶变换（STFT）与其逆变换。

约定
----
- 采用实数 FFT（``rfft``），频谱形状为 ``(n_frames, n_fft // 2 + 1)``。
- ``center=True`` 时对信号两端做 ``reflect`` 补零，使首尾帧也能被完整重建。
- 逆变换使用与分析窗相同的合成窗，并按窗能量包络归一化，从而在满足
  COLA 条件时实现（数值意义上的）无损重建。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError
from ..typing import ComplexArray, FloatArray
from .framing import frame_signal
from .window import get_window


def _resolve_hop(n_fft: int, hop_length: int | None) -> int:
    return n_fft // 4 if hop_length is None else hop_length


def stft(
    x: FloatArray,
    n_fft: int = 512,
    hop_length: int | None = None,
    window: str = "hann",
    center: bool = True,
) -> ComplexArray:
    """计算一维信号的 STFT。

    Parameters
    ----------
    x:
        一维实数波形。
    n_fft:
        帧长 / FFT 点数。
    hop_length:
        帧移，默认 ``n_fft // 4``（75% 重叠）。
    window:
        分析窗名称，见 :data:`sepkit.dsp.window.SUPPORTED_WINDOWS`。
    center:
        是否对两端做反射补零。
    """
    if x.ndim != 1:
        raise ShapeError(f"expected a 1-D signal, got shape {x.shape}")
    hop = _resolve_hop(n_fft, hop_length)
    win = get_window(window, n_fft)

    padded = np.pad(x, n_fft // 2, mode="reflect") if center else x
    # 右侧补零，保证最后一帧完整（避免尾部样本被丢弃）。
    remainder = (padded.shape[0] - n_fft) % hop
    if remainder != 0:
        padded = np.pad(padded, (0, hop - remainder), mode="constant")

    frames = frame_signal(padded, n_fft, hop)
    frames = frames * win[None, :]
    return np.fft.rfft(frames, axis=1)
