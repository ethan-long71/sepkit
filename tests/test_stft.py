import numpy as np
import pytest

from sepkit.dsp.stft import istft, stft


def _random_signal(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n).astype(np.float64)


@pytest.mark.parametrize("n_fft,hop", [(256, 64), (512, 128), (1024, 256)])
def test_perfect_reconstruction(n_fft, hop):
    x = _random_signal(16000)
    spec = stft(x, n_fft=n_fft, hop_length=hop)
    y = istft(spec, n_fft=n_fft, hop_length=hop, length=x.shape[0])
    assert y.shape == x.shape
    assert np.max(np.abs(x - y)) < 1e-8


def test_stft_shape():
    x = _random_signal(4000)
    spec = stft(x, n_fft=512, hop_length=128)
    assert spec.shape[1] == 512 // 2 + 1
    assert np.iscomplexobj(spec)


def test_reconstruction_with_hamming_window():
    x = _random_signal(8000, seed=3)
    spec = stft(x, n_fft=512, hop_length=128, window="hamming")
    y = istft(spec, n_fft=512, hop_length=128, window="hamming", length=x.shape[0])
    assert np.max(np.abs(x - y)) < 1e-8


def test_default_hop_is_quarter():
    x = _random_signal(8000, seed=5)
    spec = stft(x, n_fft=512)
    y = istft(spec, n_fft=512, length=x.shape[0])
    assert np.max(np.abs(x - y)) < 1e-8
