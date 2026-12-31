"""Tests for CFMRatioEstimator."""
from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from Halo_VLA.rl.algorithms.fpo.cfm_ratio_estimator import CFMRatioEstimator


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


def test_cfm_ratio_identity_invariant() -> None:
    """When actor == old_actor, ratio == 1.0 and log_ratio == 0.0."""
    torch.manual_seed(0)
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    est = CFMRatioEstimator(num_cfm_samples=4)

    obs = torch.randn(5, 6)
    actions = torch.randn(5, 3)
    gen = torch.Generator().manual_seed(42)

    out = est.estimate(obs=obs, actions=actions, actor=actor, old_actor=old_actor, generator=gen)

    assert torch.allclose(out["log_ratio"], torch.zeros(5), atol=1e-5)
    assert torch.allclose(out["ratio"], torch.ones(5), atol=1e-5)


def test_cfm_ratio_gradient_flow_only_to_current_actor() -> None:
    """Gradients flow to current actor and NOT to old_actor."""
    torch.manual_seed(1)
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in old_actor.parameters():
            p.add_(0.2)

    est = CFMRatioEstimator(num_cfm_samples=4)
    obs = torch.randn(4, 6)
    actions = torch.randn(4, 3)
    out = est.estimate(obs=obs, actions=actions, actor=actor, old_actor=old_actor)

    out["ratio"].sum().backward()

    actor_grads = [p.grad for p in actor.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in actor_grads)
    assert all(p.grad is None for p in old_actor.parameters())


def test_cfm_ratio_clamping_within_max_log_ratio() -> None:
    """log_ratio is clamped to [-max_log_ratio, max_log_ratio]."""
    torch.manual_seed(2)
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in old_actor.parameters():
            p.add_(5.0)

    max_lr = 0.5
    est = CFMRatioEstimator(num_cfm_samples=4, ratio_temperature=50.0, max_log_ratio=max_lr)
    obs = torch.randn(6, 6)
    actions = torch.randn(6, 3)
    out = est.estimate(obs=obs, actions=actions, actor=actor, old_actor=old_actor)

    assert torch.all(out["log_ratio"] >= -max_lr - 1e-6)
    assert torch.all(out["log_ratio"] <= max_lr + 1e-6)


def test_cfm_ratio_mse_vs_huber_modes() -> None:
    """Both mse and huber loss modes run cleanly and differ on large residuals."""
    torch.manual_seed(3)
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in old_actor.parameters():
            p.add_(1.0)

    obs = torch.randn(4, 6)
    actions = torch.randn(4, 3) * 5.0

    est_mse = CFMRatioEstimator(num_cfm_samples=4, loss_type="mse")
    est_huber = CFMRatioEstimator(num_cfm_samples=4, loss_type="huber", huber_delta=0.5)

    out_mse = est_mse.estimate(
        obs=obs, actions=actions, actor=actor, old_actor=old_actor, generator=torch.Generator().manual_seed(9)
    )
    out_huber = est_huber.estimate(
        obs=obs, actions=actions, actor=actor, old_actor=old_actor, generator=torch.Generator().manual_seed(9)
    )

    assert torch.isfinite(out_mse["ratio"]).all()
    assert torch.isfinite(out_huber["ratio"]).all()
    assert not torch.allclose(out_mse["cfm_loss_new"], out_huber["cfm_loss_new"])


def test_cfm_ratio_seeded_determinism() -> None:
    """Identically seeded generators yield identical estimates."""
    torch.manual_seed(4)
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    with torch.no_grad():
        for p in old_actor.parameters():
            p.add_(0.1)

    est = CFMRatioEstimator(num_cfm_samples=4)
    obs = torch.randn(4, 6)
    actions = torch.randn(4, 3)

    out_a = est.estimate(
        obs=obs, actions=actions, actor=actor, old_actor=old_actor, generator=torch.Generator().manual_seed(77)
    )
    out_b = est.estimate(
        obs=obs, actions=actions, actor=actor, old_actor=old_actor, generator=torch.Generator().manual_seed(77)
    )

    for key in ("ratio", "log_ratio", "cfm_loss_new", "cfm_loss_old"):
        assert torch.allclose(out_a[key], out_b[key], atol=1e-6)


def test_cfm_ratio_invalid_shapes_raise_value_error() -> None:
    """Invalid tensor ranks or mismatched batch sizes raise ValueError."""
    actor = _TinyVelocityActor()
    old_actor = copy.deepcopy(actor)
    est = CFMRatioEstimator(num_cfm_samples=4)

    with pytest.raises(ValueError):
        est.estimate(obs=torch.randn(6), actions=torch.randn(4, 3), actor=actor, old_actor=old_actor)

    with pytest.raises(ValueError):
        est.estimate(obs=torch.randn(4, 6), actions=torch.randn(5, 3), actor=actor, old_actor=old_actor)
