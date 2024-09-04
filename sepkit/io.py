"""极简 WAV 读写（仅依赖标准库 ``wave`` 与 NumPy）。

只支持 PCM 16-bit 与 32-bit float，够用于离线示例与测试，不引入额外依赖。
多声道以 ``(n_channels, n_samples)`` 表示，单声道返回一维数组。
"""

from __future__ import annotations

import wave

import numpy as np

from .exceptions import ConfigError
from .typing import FloatArray


def write_wav(path: str, data: FloatArray, sample_rate: int = 16000) -> None:
    """把 ``[-1, 1]`` 范围的浮点波形写成 16-bit PCM WAV。

    ``data`` 为一维（单声道）或 ``(n_channels, n_samples)``（多声道）。
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ConfigError(f"data must be 1-D or 2-D, got shape {arr.shape}")

    clipped = np.clip(arr, -1.0, 1.0)
    ints = (clipped * 32767.0).astype("<i2")
    # 交织声道：(n_samples, n_channels) -> bytes。
    interleaved = ints.T.reshape(-1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(arr.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())


def read_wav(path: str) -> tuple[FloatArray, int]:
    """读取 16-bit PCM WAV，返回 ``(data, sample_rate)``。

    单声道返回一维数组，多声道返回 ``(n_channels, n_samples)``。
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ConfigError(f"only 16-bit PCM is supported, got sampwidth={sampwidth}")

    ints = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
    if n_channels > 1:
        ints = ints.reshape(-1, n_channels).T
    return ints, sample_rate
