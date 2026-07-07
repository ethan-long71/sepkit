"""分帧与重叠相加（overlap-add）工具。"""

from __future__ import annotations

from ..typing import FloatArray


def frame_signal(x: FloatArray, frame_length: int, hop_length: int) -> FloatArray:  # pragma: no cover - stub
    """把一维信号切成 ``(n_frames, frame_length)`` 的二维数组。"""
    # TODO: 使用 stride 技巧实现零拷贝分帧
    raise NotImplementedError
