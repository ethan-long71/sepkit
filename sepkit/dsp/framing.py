"""分帧与重叠相加（overlap-add）工具。"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..exceptions import ShapeError
from ..typing import FloatArray


def num_frames(n_samples: int, frame_length: int, hop_length: int) -> int:
    """给定信号长度，返回分帧后（不补零、丢弃不足一帧的尾部）的帧数。"""
    if n_samples < frame_length:
        return 0
    return 1 + (n_samples - frame_length) // hop_length


def frame_signal(x: FloatArray, frame_length: int, hop_length: int) -> FloatArray:
    """把一维信号切成 ``(n_frames, frame_length)`` 的二维数组。

    使用 :func:`numpy.lib.stride_tricks.sliding_window_view` 做零拷贝滑窗，
    再按 ``hop_length`` 抽取。不足一帧的尾部样本会被丢弃。
    """
    if x.ndim != 1:
        raise ShapeError(f"expected a 1-D signal, got shape {x.shape}")
    if frame_length <= 0 or hop_length <= 0:
        raise ShapeError("frame_length and hop_length must be positive")
    if x.shape[0] < frame_length:
        return np.empty((0, frame_length), dtype=x.dtype)
    windows = sliding_window_view(x, frame_length)
    return np.ascontiguousarray(windows[::hop_length])
