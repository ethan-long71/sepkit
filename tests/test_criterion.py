import numpy as np
import pytest

from sepkit.metrics.sisdr import si_sdr
from sepkit.pit.criterion import pairwise_matrix, reorder, resolve_permutation


def test_resolve_recovers_shuffled_order():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((3, 4000))
    # 打乱估计顺序（估计 = 参考的置换）。
    shuffle = [2, 0, 1]
    est = ref[shuffle]
    result = resolve_permutation(est, ref, si_sdr, maximize=True)
    # 匹配后应几乎完美，SI-SDR 很高。
    assert result.score > 60.0
    # 重排后应还原参考顺序。
    aligned = reorder(est, result.permutation)
    assert np.allclose(aligned, ref)


def test_pairwise_matrix_shape():
    rng = np.random.default_rng(1)
    est = rng.standard_normal((2, 1000))
    ref = rng.standard_normal((2, 1000))
    mat = pairwise_matrix(est, ref, si_sdr)
    assert mat.shape == (2, 2)


def test_resolve_matches_for_many_sources():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal((8, 2000))
    shuffle = rng.permutation(8)
    est = ref[shuffle]
    result = resolve_permutation(est, ref, si_sdr, maximize=True)
    aligned = reorder(est, result.permutation)
    assert np.allclose(aligned, ref)


def test_minimize_metric():
    # 用 MSE 作为“越小越好”的指标。
    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    ref = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    est = ref[[1, 0]]
    result = resolve_permutation(est, ref, mse, maximize=False)
    assert result.permutation == (1, 0)
    assert result.score == pytest.approx(0.0, abs=1e-9)
