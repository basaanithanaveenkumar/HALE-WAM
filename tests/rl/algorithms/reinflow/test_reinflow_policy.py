"""Tests for ReinFlowPolicy stochastic chain rollout and evaluation."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.reinflow.noise_network import NoiseNetwork
from Halo_VLA.rl.algorithms.reinflow.reinflow_config import ReinFlowConfig
from Halo_VLA.rl.algorithms.reinflow.reinflow_policy import ReinFlowPolicy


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


def _make_policy(obs_dim: int = 6, act_dim: int = 3, num_steps: int = 4) -> ReinFlowPolicy:
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    noise_net = NoiseNetwork(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=16,
        sigma_min=0.02,
        sigma_max=0.4,
        init_sigma=0.1,
    )
    cfg = ReinFlowConfig(num_flow_steps=num_steps, sigma_min=0.02, sigma_max=0.4, init_sigma=0.1)
    return ReinFlowPolicy(actor, noise_net, config=cfg)


def test_sample_with_extras_shapes_and_chain_endpoint() -> None:
    """explore=True returns (action [B, A], log_prob [B], {'chain': [B, K+1, A]})."""
    torch.manual_seed(0)
    batch, obs_dim, act_dim, steps = 4, 6, 3, 5
    policy = _make_policy(obs_dim=obs_dim, act_dim=act_dim, num_steps=steps)
    obs = torch.randn(batch, obs_dim)

    action, log_prob, extras = policy.sample_with_extras(obs, explore=True)

    assert action.shape == (batch, act_dim)
    assert log_prob.shape == (batch,)
    assert "chain" in extras
    assert extras["chain"].shape == (batch, steps + 1, act_dim)
    assert torch.allclose(extras["chain"][:, -1, :], action, atol=1e-6)
    assert torch.isfinite(log_prob).all()


def test_deterministic_explore_false_matches_forward() -> None:
    """explore=False discards noise and matches deterministic forward()."""
    torch.manual_seed(1)
    policy = _make_policy(obs_dim=6, act_dim=3, num_steps=4)
    obs = torch.randn(4, 6)

    act_det, _, _ = policy.sample_with_extras(obs, explore=False)
    act_fwd = policy(obs)

    assert torch.allclose(act_det, act_fwd, atol=1e-6)


def test_evaluate_chain_matches_rollout_log_prob() -> None:
    """evaluate_chain reproduces rollout log_prob numerically within atol=1e-4."""
    torch.manual_seed(2)
    policy = _make_policy(obs_dim=6, act_dim=3, num_steps=4)
    obs = torch.randn(5, 6)
    gens = [torch.Generator().manual_seed(100 + i) for i in range(5)]

    _, rollout_lp, extras = policy.sample_with_extras(obs, explore=True, generators=gens)
    eval_lp, entropy, mean_sigma = policy.evaluate_chain(obs, extras["chain"])

    assert eval_lp.shape == (5,)
    assert entropy.shape == (5,)
    assert mean_sigma.ndim == 0
    assert torch.allclose(eval_lp, rollout_lp, atol=1e-4)
    assert 0.02 <= mean_sigma.item() <= 0.4


def test_evaluate_chain_gradients_flow_to_actor_and_noise_net() -> None:
    """Backprop through evaluate_chain produces non-zero grads on both base_actor and noise_net."""
    torch.manual_seed(3)
    policy = _make_policy(obs_dim=6, act_dim=3, num_steps=4)
    obs = torch.randn(4, 6)

    with torch.no_grad():
        _, _, extras = policy.sample_with_extras(obs, explore=True)

    eval_lp, entropy, _ = policy.evaluate_chain(obs, extras["chain"])
    loss = -(eval_lp.mean() + 0.01 * entropy.mean())
    loss.backward()

    actor_grads = [p.grad for p in policy.base_actor.parameters() if p.requires_grad]
    noise_grads = [p.grad for p in policy.noise_net.parameters() if p.requires_grad]

    assert any(g is not None and g.abs().sum().item() > 0.0 for g in actor_grads)
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in noise_grads)


def test_seeded_generators_determinism() -> None:
    """Identically seeded per-item generators yield identical rollouts."""
    torch.manual_seed(4)
    policy = _make_policy(obs_dim=6, act_dim=3, num_steps=4)
    obs = torch.randn(3, 6)

    gens_a = [torch.Generator().manual_seed(10 + i) for i in range(3)]
    gens_b = [torch.Generator().manual_seed(10 + i) for i in range(3)]

    act_a, lp_a, ext_a = policy.sample_with_extras(obs, explore=True, generators=gens_a)
    act_b, lp_b, ext_b = policy.sample_with_extras(obs, explore=True, generators=gens_b)

    assert torch.allclose(act_a, act_b, atol=1e-6)
    assert torch.allclose(lp_a, lp_b, atol=1e-6)
    assert torch.allclose(ext_a["chain"], ext_b["chain"], atol=1e-6)


def test_invalid_inputs_raise_value_error() -> None:
    """Invalid base_actor or invalid tensor shapes raise ValueError."""
    with pytest.raises(ValueError):
        ReinFlowPolicy(nn.Linear(4, 2))

    policy = _make_policy(obs_dim=6, act_dim=3, num_steps=4)
    with pytest.raises(ValueError):
        policy.sample_with_extras(torch.randn(6))  # 1D obs

    with pytest.raises(ValueError):
        policy.evaluate_chain(torch.randn(4, 6), torch.randn(4, 3, 3))  # wrong K+1
