"""Tests for PiRLPolicy in both flow_noise and flow_sde modes."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_policy import PiRLPolicy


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


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_sample_with_extras_shapes_and_evaluate_chain_match(mode: str) -> None:
    """sample_with_extras returns (act, log_prob, {chain}) and evaluate_chain matches log_prob."""
    torch.manual_seed(0)
    obs_dim, act_dim, num_steps, batch_size = 6, 4, 4, 3
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    cfg = PiRLConfig(mode=mode, num_flow_steps=num_steps, eval_steps=num_steps)  # type: ignore[arg-type]
    policy = PiRLPolicy(actor, config=cfg)

    obs = torch.randn(batch_size, obs_dim)
    gens = [torch.Generator().manual_seed(10 + i) for i in range(batch_size)]
    with torch.no_grad():
        act, log_prob, extras = policy.sample_with_extras(obs, explore=True, generators=gens)

    assert act.shape == (batch_size, act_dim)
    assert log_prob.shape == (batch_size,)
    assert "chain" in extras
    chain = extras["chain"]
    assert chain.shape == (batch_size, num_steps + 1, act_dim)
    assert torch.allclose(act, chain[:, -1, :], atol=1e-6)

    eval_lp, entropy, mean_sigma = policy.evaluate_chain(obs, chain)
    assert eval_lp.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert mean_sigma.ndim == 0
    assert torch.allclose(eval_lp, log_prob, atol=1e-4)


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_deterministic_explore_false_matches_forward(mode: str) -> None:
    """explore=False produces the exact same deterministic ODE action as forward()."""
    torch.manual_seed(1)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    cfg = PiRLConfig(mode=mode, num_flow_steps=4, eval_steps=4)  # type: ignore[arg-type]
    policy = PiRLPolicy(actor, config=cfg)

    obs = torch.randn(3, 6)
    with torch.no_grad():
        act_det, _, _ = policy.sample_with_extras(obs, explore=False)
        act_fwd = policy(obs)

    assert torch.allclose(act_det, act_fwd, atol=1e-6)


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_generator_determinism(mode: str) -> None:
    """Identical per-item generators yield identical actions, log_probs, and chains."""
    torch.manual_seed(2)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    cfg = PiRLConfig(mode=mode, num_flow_steps=4, eval_steps=4)  # type: ignore[arg-type]
    policy = PiRLPolicy(actor, config=cfg)

    obs = torch.randn(3, 6)
    gens_a = [torch.Generator().manual_seed(42 + i) for i in range(3)]
    gens_b = [torch.Generator().manual_seed(42 + i) for i in range(3)]

    with torch.no_grad():
        act_a, lp_a, ext_a = policy.sample_with_extras(obs, explore=True, generators=gens_a)
        act_b, lp_b, ext_b = policy.sample_with_extras(obs, explore=True, generators=gens_b)

    assert torch.allclose(act_a, act_b, atol=0.0)
    assert torch.allclose(lp_a, lp_b, atol=0.0)
    assert torch.allclose(ext_a["chain"], ext_b["chain"], atol=0.0)


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_evaluate_chain_gradients_flow(mode: str) -> None:
    """Loss on evaluate_chain backpropagates non-zero gradients to policy parameters."""
    torch.manual_seed(3)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    cfg = PiRLConfig(mode=mode, num_flow_steps=4, eval_steps=4)  # type: ignore[arg-type]
    policy = PiRLPolicy(actor, config=cfg)

    obs = torch.randn(4, 6)
    with torch.no_grad():
        _, _, extras = policy.sample_with_extras(obs, explore=True)

    eval_lp, entropy, _ = policy.evaluate_chain(obs, extras["chain"])
    loss = -(eval_lp.mean() + 0.01 * entropy.mean())
    loss.backward()

    actor_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert len(actor_grads) > 0
    assert any(g.abs().sum().item() > 0.0 for g in actor_grads)


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_ref_kl_zero_when_weights_equal_and_positive_when_perturbed(mode: str) -> None:
    """ref_kl is 0 when ref_actor matches base_actor, and > 0 after perturbing ref_actor."""
    torch.manual_seed(4)
    actor = _TinyVelocityActor(obs_dim=6, act_dim=4, num_steps=4)
    ref_actor = copy.deepcopy(actor)
    cfg = PiRLConfig(mode=mode, num_flow_steps=4, eval_steps=4)  # type: ignore[arg-type]
    policy = PiRLPolicy(actor, config=cfg)

    obs = torch.randn(4, 6)
    with torch.no_grad():
        _, _, extras = policy.sample_with_extras(obs, explore=True)
        kl_equal = policy.ref_kl(obs, extras["chain"], ref_actor)

    assert kl_equal.shape == (4,)
    assert torch.allclose(kl_equal, torch.zeros_like(kl_equal), atol=1e-6)

    with torch.no_grad():
        for p in ref_actor.parameters():
            p.add_(0.25)
        kl_diff = policy.ref_kl(obs, extras["chain"], ref_actor)

    assert (kl_diff > 0.0).all()
