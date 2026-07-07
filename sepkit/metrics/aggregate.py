"""端到端的分离质量评估：在最优置换下汇总多项指标。

把 :mod:`sepkit.pit` 的置换求解与 :mod:`sepkit.metrics` 的各项指标组合起来，
一次性给出一组估计相对参考的整体表现。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..exceptions import ShapeError
from ..pit.criterion import reorder, resolve_permutation
from ..typing import FloatArray
from .bss_eval import bss_eval_sources
from .sisdr import si_sdr, si_sdr_improvement


@dataclass(frozen=True)
class EvaluationReport:
    """一次评估的完整结果。"""

    permutation: tuple[int, ...]
    si_sdr: list[float]
    si_sdri: list[float]
    sdr: list[float]
    sir: list[float]
    sar: list[float]
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def mean_si_sdr(self) -> float:
        return float(np.mean(self.si_sdr))

    @property
    def mean_si_sdri(self) -> float:
        return float(np.mean(self.si_sdri))


def evaluate_separation(
    estimates: FloatArray,
    references: FloatArray,
    mixture: FloatArray | None = None,
) -> EvaluationReport:
    """在最优置换下评估分离结果。

    Parameters
    ----------
    estimates:
        估计源，形状 ``(n_src, n_samples)``。
    references:
        参考源，形状 ``(n_src, n_samples)``。
    mixture:
        混合波形；提供后可额外计算 SI-SDRi。
    """
    est = np.asarray(estimates, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    if est.shape != ref.shape:
        raise ShapeError(f"estimates/references shape mismatch: {est.shape} vs {ref.shape}")

    matched = resolve_permutation(est, ref, si_sdr, maximize=True)
    aligned = reorder(est, matched.permutation)

    n_src = ref.shape[0]
    si_sdr_vals: list[float] = []
    si_sdri_vals: list[float] = []
    sdr_vals: list[float] = []
    sir_vals: list[float] = []
    sar_vals: list[float] = []

    for k in range(n_src):
        si_sdr_vals.append(si_sdr(aligned[k], ref[k]))
        if mixture is not None:
            si_sdri_vals.append(si_sdr_improvement(aligned[k], ref[k], mixture))
        # 把第 k 个源排在首位，其余作为干扰。
        order = [k] + [j for j in range(n_src) if j != k]
        m = bss_eval_sources(aligned[k], ref[order])
        sdr_vals.append(m.sdr)
        sir_vals.append(m.sir)
        sar_vals.append(m.sar)

    return EvaluationReport(
        permutation=matched.permutation,
        si_sdr=si_sdr_vals,
        si_sdri=si_sdri_vals,
        sdr=sdr_vals,
        sir=sir_vals,
        sar=sar_vals,
    )
