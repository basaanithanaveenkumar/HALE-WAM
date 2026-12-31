"""Tests for FlowGRPOPolicy exploration, deterministic eval, and actor validation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_policy import FlowGRPOPolicy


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


def test_explore_returns_chain_and_log_prob() -> None:
    """explore=True samples SDE chain of length train_steps+1 and finite log_prob."""
    torch.manual_seed(0)
    cfg = FlowGRPOConfig(train_steps=4, eval_steps=8, noise_level=0.5)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    policy = FlowGRPOPolicy(actor, cfg)
    obs = torch.randn(3, 6)
    gens = [torch.Generator().manual_seed(i) for i in range(3)]

    action, log_prob, extras = policy.sample_with_extras(obs, explore=True, generators=gens)
    assert action.shape == (3, 4)
    assert log_prob.shape == (3,)
    assert torch.isfinite(log_prob).all()
    assert "chain" in extras
    assert extras["chain"].shape == (3, cfg.train_steps + 1, 4)


def test_eval_deterministic_ode_matches_forward_and_empty_extras() -> None:
    """explore=False runs deterministic ODE for eval_steps, returns {} extras, and matches forward()."""
    torch.manual_seed(1)
    cfg = FlowGRPOConfig(train_steps=4, eval_steps=8, noise_level=0.5)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    policy = FlowGRPOPolicy(actor, cfg)
    obs = torch.randn(4, 6)

    action_eval, log_prob, extras = policy.sample_with_extras(obs, explore=False)
    action_fwd = policy(obs)

    assert extras == {}
    assert action_eval.shape == (4, 4)
    assert log_prob.shape == (4,)
    assert torch.allclose(action_eval, action_fwd, atol=1e-6)


def test_invalid_actor_missing_velocity_raises_value_error() -> None:
    """Wrapping a module without .velocity raises ValueError."""
    cfg = FlowGRPOConfig()
    bad_actor = nn.Linear(6, 4)

    with pytest.raises(ValueError):
        FlowGRPOPolicy(bad_actor, cfg)
