"""Tests for RAMPolicy ODE sampling, determinism, and validation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.ram.ram_policy import RAMPolicy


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


def test_sample_with_extras_returns_zero_log_prob_and_empty_extras() -> None:
    """sample_with_extras returns zero log_prob and empty extras dict (no chain stored)."""
    torch.manual_seed(0)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    policy = RAMPolicy(actor, num_flow_steps=4, init_noise_std=0.15)
    obs = torch.randn(5, 6)

    x_1, log_prob, extras = policy.sample_with_extras(obs, explore=True)
    assert x_1.shape == (5, 4)
    assert log_prob.shape == (5,)
    assert torch.allclose(log_prob, torch.zeros_like(log_prob))
    assert extras == {}


def test_deterministic_eval_matches_forward() -> None:
    """explore=False starts from zeros and matches forward(obs)."""
    torch.manual_seed(1)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    policy = RAMPolicy(actor, num_flow_steps=6, init_noise_std=0.2)
    obs = torch.randn(4, 6)

    x_eval, log_prob, extras = policy.sample_with_extras(obs, explore=False)
    x_fwd = policy(obs)

    assert extras == {}
    assert torch.allclose(log_prob, torch.zeros_like(log_prob))
    assert torch.allclose(x_eval, x_fwd, atol=1e-6)


def test_seeded_determinism() -> None:
    """Identical generators produce identical exploratory ODE samples."""
    torch.manual_seed(2)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    policy = RAMPolicy(actor, num_flow_steps=4, init_noise_std=0.2)
    obs = torch.randn(3, 6)

    x_a, _, _ = policy.sample_with_extras(
        obs, explore=True, generators=torch.Generator().manual_seed(123)
    )
    x_b, _, _ = policy.sample_with_extras(
        obs, explore=True, generators=torch.Generator().manual_seed(123)
    )
    assert torch.allclose(x_a, x_b, atol=1e-6)


def test_invalid_num_flow_steps_raises_value_error() -> None:
    """num_flow_steps < 1 raises ValueError."""
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    with pytest.raises(ValueError):
        RAMPolicy(actor, num_flow_steps=0)
