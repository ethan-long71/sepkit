import numpy as np
import pytest

from sepkit.dsp.framing import frame_signal, num_frames, overlap_add
from sepkit.exceptions import ShapeError


def test_num_frames_matches_framing():
    x = np.arange(1000, dtype=np.float64)
    frames = frame_signal(x, frame_length=64, hop_length=16)
    assert frames.shape[0] == num_frames(1000, 64, 16)


def test_frame_shapes():
    x = np.arange(100, dtype=np.float64)
    frames = frame_signal(x, frame_length=10, hop_length=5)
    assert frames.shape == (19, 10)
    # 第二帧应从第 5 个样本开始。
    assert frames[1, 0] == 5.0


def test_short_signal_returns_empty():
    x = np.arange(5, dtype=np.float64)
    frames = frame_signal(x, frame_length=10, hop_length=5)
    assert frames.shape == (0, 10)


def test_overlap_add_inverts_non_overlapping_frames():
    x = np.arange(80, dtype=np.float64)
    frames = frame_signal(x, frame_length=8, hop_length=8)
    rebuilt = overlap_add(frames, hop_length=8)
    assert np.allclose(rebuilt, x[: rebuilt.shape[0]])


def test_overlap_add_accumulates_overlap():
    frames = np.ones((3, 4), dtype=np.float64)
    out = overlap_add(frames, hop_length=2)
    # 中段被两帧覆盖，值为 2。
    assert out[3] == 2.0


def test_frame_signal_rejects_2d():
    with pytest.raises(ShapeError):
        frame_signal(np.zeros((2, 2)), 2, 1)
