"""Tests for RAMTargetBuilder analytic re-noising and reward-corrected targets."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.ram.ram_target_builder import RAMTargetBuilder


class _TinyVelocityActor(nn.Module):
    """Minimal CPU flow-matching actor exposing .velocity(x_t, t, obs)."""

    def __init__(self, obs_dim: int = 6, act_dim: int = 4, num_steps: int = 4) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_steps = num_steps
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim + 1, 16),
            nn.Tanh(),
            nn.Linear(16, act_dim),
        )

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        t_col = t.reshape(-1, 1).to(dtype=x_t.dtype, device=x_t.device)
        return self.net(torch.cat([x_t, obs, t_col], dim=-1))


def test_zero_bias_invariant_in_residual_mode() -> None:
    """When advantage == 0 in residual mode, v_target == v_ref within 1e-6."""
    torch.manual_seed(0)
    ref_actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    builder = RAMTargetBuilder(kl_beta=1.0, target_mode="residual", num_time_samples=3)
    obs = torch.randn(5, 6)
    x_1 = torch.randn(5, 4)
    adv = torch.zeros(5)
    gen = torch.Generator().manual_seed(42)

    obs_rep, x_t, t, v_target, v_ref = builder.build(ref_actor, obs, x_1, adv, generator=gen)
    assert obs_rep.shape == (15, 6)
    assert x_t.shape == (15, 4)
    assert t.shape == (15,)
    assert v_target.shape == (15, 4)
    assert v_ref.shape == (15, 4)
    assert torch.allclose(v_target, v_ref, atol=1e-6)


def test_positive_advantage_shifts_target_toward_u_cond() -> None:
    """Positive advantage tilts v_target from v_ref toward conditional velocity u_cond."""
    torch.manual_seed(1)
    ref_actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    builder = RAMTargetBuilder(kl_beta=1.0, target_mode="residual", num_time_samples=4)
    obs = torch.randn(4, 6)
    x_1 = torch.randn(4, 4)
    adv = torch.full((4,), 2.0)
    gen = torch.Generator().manual_seed(7)

    _, x_t, t, v_target, v_ref = builder.build(ref_actor, obs, x_1, adv, generator=gen)
    x_1_rep = x_1.repeat_interleave(4, dim=0)
    # From x_t = (1 - t) * eps + t * x_1 => eps = (x_t - t * x_1) / (1 - t), u_cond = x_1 - eps
    eps = (x_t - t.unsqueeze(-1) * x_1_rep) / (1.0 - t.unsqueeze(-1))
    u_cond = x_1_rep - eps

    alignment = ((v_target - v_ref) * (u_cond - v_ref)).sum(dim=-1)
    assert float(alignment.mean().item()) > 0.0


@pytest.mark.parametrize("mode", ["residual", "direct"])
def test_v_target_is_detached_in_both_modes(mode: str) -> None:
    """v_target is stop-gradient (requires_grad == False) in both residual and direct modes."""
    torch.manual_seed(2)
    ref_actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    builder = RAMTargetBuilder(kl_beta=0.5, target_mode=mode, num_time_samples=2)  # type: ignore[arg-type]
    obs = torch.randn(3, 6, requires_grad=True)
    x_1 = torch.randn(3, 4, requires_grad=True)
    adv = torch.tensor([1.0, -0.5, 0.25])

    _, _, _, v_target, v_ref = builder.build(ref_actor, obs, x_1, adv)
    assert v_target.requires_grad is False
    assert v_ref.requires_grad is False
    assert torch.isfinite(v_target).all()


def test_seeded_determinism() -> None:
    """Identical RNG generators produce identical targets."""
    torch.manual_seed(3)
    ref_actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    builder = RAMTargetBuilder(kl_beta=1.0, target_mode="residual", num_time_samples=3)
    obs = torch.randn(4, 6)
    x_1 = torch.randn(4, 4)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])

    out_a = builder.build(ref_actor, obs, x_1, adv, generator=torch.Generator().manual_seed(99))
    out_b = builder.build(ref_actor, obs, x_1, adv, generator=torch.Generator().manual_seed(99))

    for a, b in zip(out_a, out_b):
        assert torch.allclose(a, b, atol=1e-6)


def test_invalid_shapes_raise_value_error() -> None:
    """Mismatched batch sizes or wrong tensor ranks raise ValueError."""
    ref_actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    builder = RAMTargetBuilder()

    with pytest.raises(ValueError):
        builder.build(ref_actor, torch.randn(4, 6), torch.randn(3, 4), torch.zeros(4))

    with pytest.raises(ValueError):
        builder.build(ref_actor, torch.randn(4, 6), torch.randn(4, 4), torch.zeros(4, 1))
