"""置换枚举与基于枚举的最优指派。

约定使用“成本矩阵” ``cost[i, j]`` 表示把估计 ``i`` 指派给参考 ``j`` 的代价
（越小越好）。若指标是“越大越好”（如 SI-SDR），调用方应先取负。
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray


def all_permutations(n: int) -> list[tuple[int, ...]]:
    """返回 ``range(n)`` 的全部置换（``n!`` 个）。"""
    if n < 0:
        raise ValueError("n must be non-negative")
    return list(permutations(range(n)))


def best_permutation_bruteforce(cost: FloatArray) -> tuple[tuple[int, ...], float]:
    """枚举所有置换，返回使总成本最小的置换及其成本。

    Parameters
    ----------
    cost:
        形状 ``(n, n)`` 的成本矩阵。

    Returns
    -------
    perm, total:
        ``perm[i] = j`` 表示估计 ``i`` 对应参考 ``j``；``total`` 为最小总成本。
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ShapeError(f"cost must be square, got shape {cost.shape}")
    n = cost.shape[0]
    rows = np.arange(n)
    best_perm: tuple[int, ...] = tuple(range(n))
    best_total = np.inf
    for perm in permutations(range(n)):
        total = float(cost[rows, perm].sum())
        if total < best_total:
            best_total = total
            best_perm = perm
    return best_perm, best_total


def score_all_permutations(cost: FloatArray) -> FloatArray:
    """返回每个置换的总成本，顺序与 :func:`all_permutations` 一致。

    以 one-hot 置换张量做 ``einsum``，一次性算出全部 ``n!`` 个总成本，
    适合在需要同时比较所有置换时使用。
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ShapeError(f"cost must be square, got shape {cost.shape}")
    n = cost.shape[0]
    perms = all_permutations(n)
    onehot = np.zeros((len(perms), n, n), dtype=np.float64)
    for p, perm in enumerate(perms):
        onehot[p, np.arange(n), perm] = 1.0
    return np.einsum("ij,pij->p", cost, onehot)
