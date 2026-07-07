"""PyTorch 后端下的置换不变 SI-SDR 损失。

设计目标是与纯 NumPy 内核的语义保持一致，同时支持自动求导，便于训练
时域 / 时频分离网络。PyTorch 为可选依赖，缺失时给出清晰报错。
"""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING, Any

from ..exceptions import BackendError

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型检查
    import torch

_EPS = 1e-8


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 依赖缺失路径
        raise BackendError(
            "PyTorch backend requires torch; install with `pip install sepkit[torch]`"
        ) from exc
    return torch


def torch_si_sdr(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """按最后一维计算 SI-SDR（分贝），保留批维度。

    ``estimate`` / ``reference`` 形状 ``(..., n_samples)``，返回 ``(...)``。
    """
    torch = _require_torch()
    est = estimate - estimate.mean(dim=-1, keepdim=True)
    ref = reference - reference.mean(dim=-1, keepdim=True)
    ref_energy = (ref * ref).sum(dim=-1, keepdim=True) + _EPS
    alpha = (est * ref).sum(dim=-1, keepdim=True) / ref_energy
    s_target = alpha * ref
    e_noise = est - s_target
    ratio = (s_target**2).sum(dim=-1) / ((e_noise**2).sum(dim=-1) + _EPS)
    return 10.0 * torch.log10(ratio + _EPS)


def pit_sisdr_loss(estimates: torch.Tensor, references: torch.Tensor) -> torch.Tensor:
    """置换不变的负 SI-SDR 损失（越小越好）。

    Parameters
    ----------
    estimates, references:
        形状 ``(batch, n_src, n_samples)`` 的张量。

    Returns
    -------
    torch.Tensor
        标量损失，等于 ``-mean(best_permutation_si_sdr)``。
    """
    torch = _require_torch()
    if estimates.shape != references.shape:
        raise BackendError(
            f"shape mismatch: estimates {tuple(estimates.shape)} vs "
            f"references {tuple(references.shape)}"
        )
    n_src = estimates.shape[1]
    # 逐对 SI-SDR：pair[b, i, j] = si_sdr(est_i, ref_j)。
    est = estimates.unsqueeze(2)  # (b, n_src, 1, t)
    ref = references.unsqueeze(1)  # (b, 1, n_src, t)
    pair = torch_si_sdr(est, ref)  # (b, n_src, n_src)

    best = None
    for perm in permutations(range(n_src)):
        idx = torch.arange(n_src)
        perm_idx = torch.as_tensor(perm, dtype=torch.long)
        score = pair[:, idx, perm_idx].mean(dim=-1)  # (b,)
        best = score if best is None else torch.maximum(best, score)
    assert best is not None
    return -best.mean()
