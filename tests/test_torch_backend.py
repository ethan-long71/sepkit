import numpy as np
import pytest

from sepkit.metrics.sisdr import si_sdr

torch = pytest.importorskip("torch")

from sepkit.backend.torch_pit import pit_sisdr_loss, torch_si_sdr  # noqa: E402


def test_torch_si_sdr_matches_numpy():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(2000)
    est = ref + 0.1 * rng.standard_normal(2000)
    t_val = torch_si_sdr(
        torch.tensor(est, dtype=torch.float64),
        torch.tensor(ref, dtype=torch.float64),
    ).item()
    assert t_val == pytest.approx(si_sdr(est, ref), abs=1e-4)


def test_pit_loss_is_permutation_invariant():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((2, 2, 1000)).astype(np.float64)
    refs = torch.tensor(ref)
    est = refs.clone()
    swapped = est[:, [1, 0], :]
    loss_a = pit_sisdr_loss(est, refs)
    loss_b = pit_sisdr_loss(swapped, refs)
    assert torch.allclose(loss_a, loss_b, atol=1e-5)
    # 完美估计 -> 很低（很负）的损失。
    assert loss_a.item() < -30.0


def test_pit_loss_is_differentiable():
    rng = np.random.default_rng(2)
    refs = torch.tensor(rng.standard_normal((1, 2, 500)))
    est = torch.tensor(rng.standard_normal((1, 2, 500)), requires_grad=True)
    loss = pit_sisdr_loss(est, refs)
    loss.backward()
    assert est.grad is not None
    assert torch.isfinite(est.grad).all()
