import numpy as np
import pytest

from sepkit.dsp import window
from sepkit.exceptions import ConfigError


def test_supported_windows_have_expected_length():
    for name in window.SUPPORTED_WINDOWS:
        w = window.get_window(name, 64)
        assert w.shape == (64,)
        assert np.all(np.isfinite(w))


def test_hann_endpoints_are_small():
    w = window.hann(128)
    # 周期性 Hann 窗第一个样本为 0。
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert np.max(w) == pytest.approx(1.0, abs=1e-6)


def test_rect_is_all_ones():
    assert np.allclose(window.rect(16), 1.0)


def test_unknown_window_raises():
    with pytest.raises(ConfigError):
        window.get_window("blackman", 32)


def test_non_positive_length_raises():
    with pytest.raises(ConfigError):
        window.get_window("hann", 0)


def test_hann_satisfies_cola_at_half_and_quarter_hop():
    w = window.hann(256)
    assert window.check_cola(w, hop_length=128)
    assert window.check_cola(w, hop_length=64)


def test_rect_violates_cola_at_odd_hop():
    w = window.rect(256)
    # 全 1 窗在 hop 不整除窗长时包络不恒定。
    assert not window.check_cola(w, hop_length=100)
