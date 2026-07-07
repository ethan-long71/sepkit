import numpy as np
import pytest

from sepkit.exceptions import ShapeError
from sepkit.masking import masks


@pytest.fixture
def sources():
    rng = np.random.default_rng(0)
    # 两个源，10 帧，17 个频点。
    real = rng.standard_normal((2, 10, 17))
    imag = rng.standard_normal((2, 10, 17))
    return real + 1j * imag


def test_ibm_is_binary_and_partitions(sources):
    mask = masks.ideal_binary_mask(sources)
    assert set(np.unique(mask)).issubset({0.0, 1.0})
    # 每个时频点恰好分给一个源。
    assert np.allclose(mask.sum(axis=0), 1.0)


def test_irm_sums_to_one(sources):
    mask = masks.ideal_ratio_mask(sources)
    assert np.allclose(mask.sum(axis=0), 1.0, atol=1e-6)
    assert np.all(mask >= 0.0)


def test_wiener_sums_to_one(sources):
    mask = masks.wiener_mask(sources)
    assert np.allclose(mask.sum(axis=0), 1.0, atol=1e-6)


def test_psm_within_clip_range(sources):
    mask = masks.phase_sensitive_mask(sources)
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0


def test_registry_matches_functions(sources):
    assert "ibm" in masks.available_masks()
    for fn in masks.REAL_MASKS.values():
        assert fn(sources).shape == sources.shape[:1] + sources.shape[1:]


def test_wrong_rank_raises():
    with pytest.raises(ShapeError):
        masks.ideal_binary_mask(np.zeros((10, 17), dtype=complex))


def test_complex_ratio_mask_reconstructs_sources(sources):
    mixture = sources.sum(axis=0)
    cmask = masks.complex_ratio_mask(sources, mixture)
    est = cmask * mixture[None, ...]
    # cIRM 是精确解：mask * mixture 应还原各源。
    assert np.allclose(est, sources, atol=1e-6)


def test_ibm_selects_dominant_source():
    # 源 0 在所有时频点都更强，IBM 应全部给它。
    strong = 5.0 * np.ones((1, 3, 4), dtype=complex)
    weak = np.ones((1, 3, 4), dtype=complex)
    src = np.concatenate([strong, weak], axis=0)
    mask = masks.ideal_binary_mask(src)
    assert np.all(mask[0] == 1.0)
    assert np.all(mask[1] == 0.0)
