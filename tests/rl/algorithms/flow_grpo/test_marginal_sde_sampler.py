"""Tests for MarginalSDESampler Fokker-Planck SDE sampling and analytical ref-KL."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.flow_grpo.marginal_sde_sampler import MarginalSDESampler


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
        inp = torch.cat([x_t, obs, t_col], dim=-1)
        return self.net(inp)


def test_sample_chain_shape_and_exact_log_prob_match() -> None:
    """sample() chain has shape [B, K_train+1, A] and log-prob matches evaluate_chain()."""
    torch.manual_seed(0)
    cfg = FlowGRPOConfig(train_steps=4, noise_level=0.5, schedule="flow_grpo")
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    obs = torch.randn(5, 6)
    gens = [torch.Generator().manual_seed(10 + i) for i in range(5)]

    x_k, log_prob, chain = sampler.sample(actor, obs, generators=gens)
    assert x_k.shape == (5, 4)
    assert log_prob.shape == (5,)
    assert chain.shape == (5, cfg.train_steps + 1, 4)
    assert torch.allclose(x_k, chain[:, -1, :], atol=1e-6)

    eval_log_prob, kl_ref, mean_std = sampler.evaluate_chain(actor, obs, chain)
    assert kl_ref is None
    assert mean_std > 0.0
    assert torch.allclose(log_prob, eval_log_prob, atol=1e-4)


def test_analytical_kl_ref_zero_for_identical_and_positive_for_different_actors() -> None:
    """Analytical ref-KL is 0 when actor == ref_actor and strictly positive when weights differ."""
    torch.manual_seed(1)
    cfg = FlowGRPOConfig(train_steps=4, noise_level=0.5)
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    ref_actor = copy.deepcopy(actor)
    obs = torch.randn(4, 6)
    gens = [torch.Generator().manual_seed(20 + i) for i in range(4)]

    _, _, chain = sampler.sample(actor, obs, generators=gens)

    _, kl_same, _ = sampler.evaluate_chain(actor, obs, chain, ref_actor=ref_actor)
    assert kl_same is not None
    assert torch.allclose(kl_same, torch.zeros_like(kl_same), atol=1e-6)

    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.25)

    _, kl_diff, _ = sampler.evaluate_chain(actor, obs, chain, ref_actor=ref_actor)
    assert kl_diff is not None
    assert float(kl_diff.mean().item()) > 0.0


@pytest.mark.parametrize("schedule", ["flow_grpo", "cosine", "constant"])
def test_fokker_planck_drift_finite_across_all_schedules(schedule: str) -> None:
    """Sampling and evaluation produce finite, well-behaved values for every schedule."""
    torch.manual_seed(2)
    cfg = FlowGRPOConfig(train_steps=5, noise_level=0.4, schedule=schedule)  # type: ignore[arg-type]
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=5, act_dim=3)
    obs = torch.randn(3, 5)

    for t_val in (0.0, 0.25, 0.5, 0.75, 0.99):
        sigma = sampler.sigma_at(t_val)
        assert sigma >= 0.0
        assert torch.isfinite(torch.tensor(sigma))

    x_k, log_prob, chain = sampler.sample(actor, obs)
    assert torch.isfinite(x_k).all()
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(chain).all()

    eval_lp, kl_ref, mean_std = sampler.evaluate_chain(actor, obs, chain, ref_actor=actor)
    assert torch.isfinite(eval_lp).all()
    assert kl_ref is not None and torch.isfinite(kl_ref).all()
    assert mean_std > 0.0


def test_gradient_flow_through_evaluate_chain() -> None:
    """evaluate_chain() backpropagates finite gradients into actor parameters."""
    torch.manual_seed(3)
    cfg = FlowGRPOConfig(train_steps=4, noise_level=0.5)
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    ref_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.1)

    obs = torch.randn(4, 6)
    _, _, chain = sampler.sample(actor, obs)

    actor.zero_grad()
    log_prob, kl_ref, _ = sampler.evaluate_chain(actor, obs, chain.detach(), ref_actor=ref_actor)
    assert kl_ref is not None
    loss = -log_prob.mean() + 0.1 * kl_ref.mean()
    loss.backward()

    grads = [p.grad for p in actor.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in grads)
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_seeded_generator_determinism() -> None:
    """Identical per-sample CPU generators produce identical SDE samples and chains."""
    torch.manual_seed(4)
    cfg = FlowGRPOConfig(train_steps=4, noise_level=0.5)
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    obs = torch.randn(3, 6)

    gens_a = [torch.Generator().manual_seed(100 + i) for i in range(3)]
    gens_b = [torch.Generator().manual_seed(100 + i) for i in range(3)]

    x_a, lp_a, chain_a = sampler.sample(actor, obs, generators=gens_a)
    x_b, lp_b, chain_b = sampler.sample(actor, obs, generators=gens_b)

    assert torch.allclose(x_a, x_b, atol=1e-6)
    assert torch.allclose(lp_a, lp_b, atol=1e-6)
    assert torch.allclose(chain_a, chain_b, atol=1e-6)


def test_invalid_chain_length_raises_value_error() -> None:
    """evaluate_chain() raises ValueError when chain has fewer than 2 states."""
    cfg = FlowGRPOConfig(train_steps=4)
    sampler = MarginalSDESampler(cfg)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4)
    obs = torch.randn(2, 6)
    bad_chain = torch.randn(2, 1, 4)

    with pytest.raises(ValueError):
        sampler.evaluate_chain(actor, obs, bad_chain)
