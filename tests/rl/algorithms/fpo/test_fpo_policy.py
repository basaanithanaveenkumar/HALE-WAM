"""Tests for FPOPolicy sampler-agnostic flow rollout wrapper."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.fpo.fpo_policy import FPOPolicy


class _TinyVelocityActor(nn.Module):
    """Minimal CPU flow-matching actor exposing .velocity(x_t, t, obs)."""

    def __init__(self, obs_dim: int = 6, act_dim: int = 3, num_steps: int = 4) -> None:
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
        t_col = t.unsqueeze(-1) if t.ndim == 1 else t
        inp = torch.cat([x_t, t_col, obs[:, : self.obs_dim]], dim=-1)
        return self.net(inp)


def test_fpo_policy_sample_with_extras_zero_log_prob_and_base_noise() -> None:
    """sample_with_extras returns (action [B, A], zeros [B], {'base_noise': [B, A]})."""
    torch.manual_seed(0)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=3, num_steps=4)
    policy = FPOPolicy(actor, num_flow_steps=4, init_noise_std=1.0)
    obs = torch.randn(5, 6)

    action, log_prob, extras = policy.sample_with_extras(obs, explore=True)

    assert action.shape == (5, 3)
    assert log_prob.shape == (5,)
    assert torch.allclose(log_prob, torch.zeros(5))
    assert "base_noise" in extras
    assert extras["base_noise"].shape == (5, 3)
    assert torch.allclose(policy.integrate_ode(obs, extras["base_noise"]), action, atol=1e-6)


def test_fpo_policy_deterministic_explore_false_matches_forward() -> None:
    """explore=False starts from x_0 = 0 and matches forward()."""
    torch.manual_seed(1)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=3, num_steps=4)
    policy = FPOPolicy(actor, num_flow_steps=4, init_noise_std=1.0)
    obs = torch.randn(4, 6)

    act_det, lp_det, extras = policy.sample_with_extras(obs, explore=False)
    act_fwd = policy(obs)

    assert torch.allclose(act_det, act_fwd, atol=1e-6)
    assert torch.allclose(lp_det, torch.zeros(4))
    assert torch.allclose(extras["base_noise"], torch.zeros(4, 3))


def test_fpo_policy_generator_determinism() -> None:
    """Identically seeded per-item generators yield identical actions and base_noise."""
    torch.manual_seed(2)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=3, num_steps=4)
    policy = FPOPolicy(actor, num_flow_steps=4, init_noise_std=0.8)
    obs = torch.randn(3, 6)

    gens_a = [torch.Generator().manual_seed(50 + i) for i in range(3)]
    gens_b = [torch.Generator().manual_seed(50 + i) for i in range(3)]

    act_a, _, ext_a = policy.sample_with_extras(obs, explore=True, generators=gens_a)
    act_b, _, ext_b = policy.sample_with_extras(obs, explore=True, generators=gens_b)

    assert torch.allclose(act_a, act_b, atol=1e-6)
    assert torch.allclose(ext_a["base_noise"], ext_b["base_noise"], atol=1e-6)


@pytest.mark.parametrize("bad_std", [0.0, -0.5])
def test_fpo_policy_invalid_init_noise_std_raises(bad_std: float) -> None:
    """init_noise_std <= 0 raises ValueError."""
    actor = _TinyVelocityActor()
    with pytest.raises(ValueError):
        FPOPolicy(actor, init_noise_std=bad_std)
