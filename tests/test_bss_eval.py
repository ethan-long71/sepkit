import numpy as np
import pytest

from sepkit.exceptions import ShapeError
from sepkit.metrics.bss_eval import BSSMetrics, bss_eval_sources


def test_perfect_estimate_has_high_sdr():
    rng = np.random.default_rng(0)
    target = rng.standard_normal(2000)
    interferer = rng.standard_normal(2000)
    refs = np.stack([target, interferer], axis=0)
    m = bss_eval_sources(target, refs)
    assert isinstance(m, BSSMetrics)
    assert m.sdr > 60.0
    assert m.sir > 60.0


def test_interference_lowers_sir():
    rng = np.random.default_rng(1)
    target = rng.standard_normal(4000)
    interferer = rng.standard_normal(4000)
    refs = np.stack([target, interferer], axis=0)
    # 估计里混入了 40% 的干扰源。
    estimate = target + 0.4 * interferer
    m = bss_eval_sources(estimate, refs)
    clean = bss_eval_sources(target, refs)
    assert m.sir < clean.sir


def test_artifacts_lower_sar():
    rng = np.random.default_rng(2)
    target = rng.standard_normal(4000)
    interferer = rng.standard_normal(4000)
    refs = np.stack([target, interferer], axis=0)
    # 无法由任何源解释的加性成分 -> 人工痕迹。
    artifact = rng.standard_normal(4000)
    estimate = target + 0.3 * artifact
    m = bss_eval_sources(estimate, refs)
    assert m.sar < 30.0


def test_length_mismatch_raises():
    with pytest.raises(ShapeError):
        bss_eval_sources(np.zeros(10), np.zeros((2, 8)))
