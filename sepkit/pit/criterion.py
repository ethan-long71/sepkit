"""置换不变判据（PIT criterion）。

给定一组估计与一组参考，逐对计算某个指标，构造成本矩阵，再求解最优
指派，从而在“不知道输出顺序”的前提下得到最优匹配下的指标值。

指标可以是“越大越好”（如 SI-SDR）或“越小越好”（如 MSE），由
``maximize`` 参数指定。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray
from .hungarian import hungarian
from .permutations import best_permutation_bruteforce

PairMetric = Callable[[FloatArray, FloatArray], float]

# 源数超过该阈值时改用匈牙利算法，避免 n! 爆炸。
_FACTORIAL_LIMIT = 6


@dataclass(frozen=True)
class PITResult:
    """PIT 匹配结果。"""

    permutation: tuple[int, ...]
    score: float
    pairwise: FloatArray


def pairwise_matrix(
    estimates: FloatArray, references: FloatArray, metric: PairMetric
) -> FloatArray:
    """构造 ``(n_src, n_src)`` 的逐对指标矩阵 ``M[i, j] = metric(est_i, ref_j)``。"""
    est = np.asarray(estimates, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    if est.ndim != 2 or ref.ndim != 2:
        raise ShapeError("estimates and references must be 2-D (n_src, n_samples)")
    if est.shape[0] != ref.shape[0]:
        raise ShapeError(f"source count mismatch: {est.shape[0]} vs {ref.shape[0]}")
    n = est.shape[0]
    mat = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            mat[i, j] = metric(est[i], ref[j])
    return mat


def resolve_permutation(
    estimates: FloatArray,
    references: FloatArray,
    metric: PairMetric,
    *,
    maximize: bool = True,
) -> PITResult:
    """求解最优置换并返回匹配后的平均指标。

    源数 ``<= 6`` 时枚举全部置换（精确且开销可忽略），更多时切换到纯 NumPy
    的匈牙利算法。``maximize=True`` 表示指标越大越好（如 SI-SDR）。
    """
    pairwise = pairwise_matrix(estimates, references, metric)
    n = pairwise.shape[0]
    # 单源无需搜索：唯一置换即恒等，直接返回该指标。
    if n == 1:
        return PITResult(permutation=(0,), score=float(pairwise[0, 0]), pairwise=pairwise)
    # 指派求解器统一处理“最小成本”，因此对越大越好的指标取负。
    cost = -pairwise if maximize else pairwise
    if n <= _FACTORIAL_LIMIT:
        perm, total = best_permutation_bruteforce(cost)
    else:
        perm, total = hungarian(cost)
    mean_cost = total / n
    score = -mean_cost if maximize else mean_cost
    return PITResult(permutation=perm, score=float(score), pairwise=pairwise)


def reorder(estimates: FloatArray, permutation: tuple[int, ...]) -> FloatArray:
    """按 ``permutation`` 重排估计，使其与参考顺序对齐。

    ``permutation[i] = j`` 表示估计 ``i`` 对应参考 ``j``，因此把估计 ``i``
    放到输出的第 ``j`` 行。
    """
    est = np.asarray(estimates)
    out = np.empty_like(est)
    for i, j in enumerate(permutation):
        out[j] = est[i]
    return out
