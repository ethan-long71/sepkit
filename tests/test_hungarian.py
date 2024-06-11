import numpy as np
import pytest

from sepkit.pit.hungarian import hungarian
from sepkit.pit.permutations import best_permutation_bruteforce


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_hungarian_matches_bruteforce(n):
    rng = np.random.default_rng(n)
    cost = rng.standard_normal((n, n))
    perm_h, total_h = hungarian(cost)
    perm_b, total_b = best_permutation_bruteforce(cost)
    # 最优总成本必须一致（置换本身在有并列时可能不同）。
    assert total_h == pytest.approx(total_b, abs=1e-9)


def test_hungarian_is_a_valid_permutation():
    rng = np.random.default_rng(7)
    cost = rng.standard_normal((6, 6))
    perm, _ = hungarian(cost)
    assert sorted(perm) == list(range(6))


def test_hungarian_picks_obvious_diagonal():
    cost = np.array([[0.0, 9.0, 9.0], [9.0, 0.0, 9.0], [9.0, 9.0, 0.0]])
    perm, total = hungarian(cost)
    assert perm == (0, 1, 2)
    assert total == pytest.approx(0.0)


def test_hungarian_handles_larger_matrix():
    rng = np.random.default_rng(11)
    cost = rng.standard_normal((12, 12))
    perm, total = hungarian(cost)
    assert sorted(perm) == list(range(12))
