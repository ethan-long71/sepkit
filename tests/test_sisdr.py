import numpy as np
import pytest

from sepkit.metrics.sisdr import si_sdr, si_sdr_improvement, snr


def test_identical_signals_give_high_si_sdr():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2000)
    assert si_sdr(x, x) > 60.0


def test_si_sdr_is_scale_invariant():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(2000)
    est = ref + 0.05 * rng.standard_normal(2000)
    base = si_sdr(est, ref)
    scaled = si_sdr(7.3 * est, ref)
    assert base == pytest.approx(scaled, abs=1e-6)


def test_snr_penalizes_gain_mismatch():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(2000)
    # 尺度相关 SNR 对纯缩放敏感，SI-SDR 不敏感。
    assert snr(2.0 * ref, ref) < 40.0
    assert si_sdr(2.0 * ref, ref) > 60.0


def test_improvement_positive_when_estimate_better_than_mixture():
    rng = np.random.default_rng(3)
    ref = rng.standard_normal(4000)
    interferer = rng.standard_normal(4000)
    mixture = ref + interferer
    estimate = ref + 0.1 * interferer
    assert si_sdr_improvement(estimate, ref, mixture) > 0.0


def test_known_value_ten_db():
    # 构造使 ||s_target||^2 / ||e_noise||^2 = 10 -> 10 dB。
    ref = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    # 与参考正交、且零均值的误差方向。
    ortho = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0])
    assert np.dot(ref, ortho) == 0.0
    assert ortho.mean() == 0.0
    c = np.sqrt(np.dot(ref, ref) / 10.0 / np.dot(ortho, ortho))
    est = ref + c * ortho
    assert si_sdr(est, ref) == pytest.approx(10.0, abs=1e-3)


def test_negative_estimate_is_still_scale_invariant():
    rng = np.random.default_rng(9)
    ref = rng.standard_normal(1000)
    est = ref + 0.02 * rng.standard_normal(1000)
    # 反相（乘 -1）等价于负缩放，SI-SDR 不应改变。
    assert si_sdr(-est, ref) == pytest.approx(si_sdr(est, ref), abs=1e-6)


def test_dc_offset_is_ignored():
    rng = np.random.default_rng(10)
    ref = rng.standard_normal(1000)
    est = ref + 0.01 * rng.standard_normal(1000)
    base = si_sdr(est, ref)
    # 加恒定直流分量应被零均值步骤消去。
    assert si_sdr(est + 3.0, ref) == pytest.approx(base, abs=1e-6)
