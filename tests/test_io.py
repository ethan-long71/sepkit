import numpy as np

from sepkit.io import read_wav, write_wav
from sepkit.simulation.signals import tone


def test_wav_roundtrip(tmp_path):
    sr = 16000
    x = 0.5 * tone(440.0, 0.25, sample_rate=sr)
    path = str(tmp_path / "mono.wav")
    write_wav(path, x, sample_rate=sr)
    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.shape == x.shape
    # 16-bit 量化误差 < 1 个量化步长。
    assert np.max(np.abs(y - x)) < 1.0 / 32767 + 1e-6


def test_wav_stereo_roundtrip(tmp_path):
    sr = 8000
    stereo = np.stack(
        [0.3 * tone(300.0, 0.2, sample_rate=sr), 0.3 * tone(600.0, 0.2, sample_rate=sr)],
        axis=0,
    )
    path = str(tmp_path / "stereo.wav")
    write_wav(path, stereo, sample_rate=sr)
    y, _ = read_wav(path)
    assert y.shape == stereo.shape


def test_clipping_is_bounded(tmp_path):
    path = str(tmp_path / "loud.wav")
    write_wav(path, np.array([5.0, -5.0, 0.0]), sample_rate=8000)
    y, _ = read_wav(path)
    assert y.max() <= 1.0
    assert y.min() >= -1.0
