"""纯 NumPy 实现的匈牙利算法（Kuhn–Munkres）。

用于在源数较多（``n! `` 过大）时求解最小成本指派，避免依赖 SciPy。
实现基于经典的 O(n^3) Jonker–Volgenant 风格的势函数法，接口与
:func:`sepkit.pit.permutations.best_permutation_bruteforce` 保持一致。
"""

from __future__ import annotations

import numpy as np

from ..exceptions import ShapeError
from ..typing import FloatArray


def hungarian(cost: FloatArray) -> tuple[tuple[int, ...], float]:
    """求解方阵成本矩阵的最小成本指派。

    Parameters
    ----------
    cost:
        形状 ``(n, n)`` 的成本矩阵。

    Returns
    -------
    perm, total:
        ``perm[i] = j`` 表示行 ``i`` 指派到列 ``j``；``total`` 为最小总成本。
    """
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ShapeError(f"cost must be square, got shape {c.shape}")
    n = c.shape[0]
    if n == 0:
        return (), 0.0

    # 势函数法（1-indexed，参见 e-maxx 经典实现）。
    inf = np.inf
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)  # p[j] = 指派到列 j 的行（1-indexed）
    way = np.zeros(n + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = -1
            for j in range(1, n + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    perm = [0] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            perm[p[j] - 1] = j - 1
    rows = np.arange(n)
    total = float(c[rows, perm].sum())
    return tuple(perm), total
