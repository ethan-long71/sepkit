import numpy as np
import pytest

from sepkit.simulation.mixer import Mixture, mix_sources
from sepkit.simulation.signals import chirp, harmonic, tone, white_noise


def test_tone_frequency_peak():
    sr = 16000
    x = tone(1000.0, 0.5, sample_rate=sr)
    spectrum = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.shape[0], 1.0 / sr)
    peak = freqs[np.argmax(spectrum)]
    assert peak == pytest.approx(1000.0, abs=5.0)


def test_harmonic_is_normalized():
    x = harmonic(220.0, 5, 0.3)
    assert np.max(np.abs(x)) <= 1.0 + 1e-9


def test_white_noise_is_reproducible():
    a = white_noise(0.1, seed=42)
    b = white_noise(0.1, seed=42)
    assert np.array_equal(a, b)


def test_chirp_length():
    sr = 8000
    x = chirp(100.0, 2000.0, 0.25, sample_rate=sr)
    assert x.shape[0] == int(round(0.25 * sr))


def test_mixture_sum_equals_mixture():
    src = np.stack([tone(440.0, 0.2), tone(660.0, 0.2)], axis=0)
    result = mix_sources(src)
    assert isinstance(result, Mixture)
    assert np.allclose(result.sources.sum(axis=0), result.mixture)


def test_target_snr_is_accurate():
    sr = 16000
    target = tone(500.0, 1.0, sample_rate=sr)
    interferer = white_noise(1.0, sample_rate=sr, seed=1)
    src = np.stack([target, interferer], axis=0)
    result = mix_sources(src, snr_db=6.0)

    def rms(x):
        return np.sqrt(np.mean(x**2))

    measured = 20.0 * np.log10(rms(result.sources[0]) / rms(result.sources[1]))
    assert measured == pytest.approx(6.0, abs=0.2)
