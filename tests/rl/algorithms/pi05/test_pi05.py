"""Tests for the hierarchical pi0.5 subtask-conditioned flow policy and co-trainer."""
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.pi05.pi05_config import Pi05Config
from Halo_VLA.rl.algorithms.pi05.pi05_cotrainer import Pi05CoTrainer
from Halo_VLA.rl.algorithms.pi05.pi05_subtask_flow_policy import (
    Pi05SubtaskFlowPolicy,
)
from Halo_VLA.rl.registry import ALGORITHMS


def _small_config(**overrides: object) -> Pi05Config:
    defaults: dict[str, object] = {
        "obs_dim": 16,
        "act_dim": 6,
        "chunk_size": 4,
        "subtask_vocab_size": 8,
        "hidden_dim": 32,
        "num_flow_steps": 4,
    }
    defaults.update(overrides)
    return Pi05Config(**defaults)


def test_pi05_config_validation() -> None:
    """Pi05Config validates positive dimensions and non-negative loss weights."""
    cfg = _small_config()
    assert cfg.obs_dim == 16
    assert cfg.act_dim == 6

    with pytest.raises(ValidationError):
        _small_config(obs_dim=0)

    with pytest.raises(ValidationError):
        _small_config(subtask_loss_weight=-0.1)

    with pytest.raises(ValidationError):
        _small_config(num_flow_steps=0)


def test_pi05_registry() -> None:
    """Pi05SubtaskFlowPolicy is registered under 'pi05' in ALGORITHMS."""
    assert ALGORITHMS.get("pi05") is Pi05SubtaskFlowPolicy


def test_pi05_policy_shapes_and_gradients() -> None:
    """predict_subtask, velocity, sample_action, and forward produce valid shapes & grads."""
    torch.manual_seed(0)
    cfg = _small_config()
    policy = Pi05SubtaskFlowPolicy(cfg)
    obs = torch.randn(4, cfg.obs_dim, requires_grad=True)
    x_t = torch.randn(4, cfg.act_dim)
    t = torch.rand(4)
    subtask_ids = torch.randint(0, cfg.subtask_vocab_size, (4,))

    logits = policy.predict_subtask(obs)
    assert logits.shape == (4, cfg.subtask_vocab_size)
    assert torch.isfinite(logits).all()

    vel_given = policy.velocity(x_t, t, obs, subtask_ids=subtask_ids)
    vel_pred = policy.velocity(x_t, t, obs, subtask_ids=None)
    assert vel_given.shape == (4, cfg.act_dim)
    assert vel_pred.shape == (4, cfg.act_dim)

    (logits.sum() + vel_given.sum() + vel_pred.sum()).backward()
    assert obs.grad is not None and torch.isfinite(obs.grad).all()

    sampled = policy.sample_action(obs.detach(), subtask_ids=subtask_ids, num_steps=3)
    fwd = policy(obs.detach())
    assert sampled.shape == (4, cfg.act_dim)
    assert fwd.shape == (4, cfg.act_dim)
    assert torch.isfinite(sampled).all() and torch.isfinite(fwd).all()

    with pytest.raises(ValueError):
        policy.predict_subtask(torch.randn(4, cfg.obs_dim + 1))


def test_pi05_cotrainer_web_and_robot_batches() -> None:
    """Pi05CoTrainer handles web-only (actions=None) and robot action batches."""
    torch.manual_seed(1)
    cfg = _small_config()
    policy = Pi05SubtaskFlowPolicy(cfg)
    trainer = Pi05CoTrainer(policy, lr=1e-3, config=cfg)

    obs = torch.randn(4, cfg.obs_dim)
    subtask_ids = torch.randint(0, cfg.subtask_vocab_size, (4,))
    actions = torch.randn(4, cfg.act_dim)
    action_mask = torch.tensor([1.0, 1.0, 0.0, 1.0])

    # Web-only batch (no robot actions)
    web_losses = trainer.compute_losses(obs, subtask_ids, actions=None)
    assert isinstance(web_losses, dict) and len(web_losses) >= 1
    for v in web_losses.values():
        assert torch.isfinite(v).all()

    web_metrics = trainer.step(obs, subtask_ids, actions=None)
    assert isinstance(web_metrics, dict) and len(web_metrics) >= 1

    # Robot batch with action mask
    robot_metrics = trainer.step(obs, subtask_ids, actions=actions, action_mask=action_mask)
    assert isinstance(robot_metrics, dict) and len(robot_metrics) >= 1
    for v in robot_metrics.values():
        assert isinstance(v, float) and torch.isfinite(torch.tensor(v))


def test_pi05_stop_grad_subtask_to_flow() -> None:
    """stop_grad_subtask_to_flow blocks flow gradients into the subtask prediction head."""
    torch.manual_seed(2)
    obs = torch.randn(4, 16)
    x_t = torch.randn(4, 6)
    t = torch.rand(4)

    policy_sg = Pi05SubtaskFlowPolicy(_small_config(stop_grad_subtask_to_flow=True))
    policy_sg.zero_grad()
    policy_sg.velocity(x_t, t, obs, subtask_ids=None).pow(2).mean().backward()

    policy_nosg = Pi05SubtaskFlowPolicy(_small_config(stop_grad_subtask_to_flow=False))
    policy_nosg.zero_grad()
    policy_nosg.velocity(x_t, t, obs, subtask_ids=None).pow(2).mean().backward()

    sg_grads = [
        p.grad.abs().sum().item()
        for n, p in policy_sg.named_parameters()
        if "subtask" in n.lower() and p.grad is not None
    ]
    nosg_grads = [
        p.grad.abs().sum().item()
        for n, p in policy_nosg.named_parameters()
        if "subtask" in n.lower() and p.grad is not None
    ]
    assert sum(sg_grads) == 0.0
    assert sum(nosg_grads) > 0.0


def test_pi05_cotrainer_rl_step() -> None:
    """rl_step executes a reward-weighted flow-matching update and returns finite metrics."""
    torch.manual_seed(3)
    cfg = _small_config()
    policy = Pi05SubtaskFlowPolicy(cfg)
    trainer = Pi05CoTrainer(policy, lr=1e-3, config=cfg)

    obs = torch.randn(4, cfg.obs_dim)
    actions = torch.randn(4, cfg.act_dim)
    advantages = torch.tensor([1.5, -0.5, 0.2, 2.0])
    subtask_ids = torch.randint(0, cfg.subtask_vocab_size, (4,))

    before = [p.detach().clone() for p in policy.parameters()]
    metrics = trainer.rl_step(obs, actions, advantages, subtask_ids=subtask_ids)

    assert isinstance(metrics, dict) and len(metrics) >= 1
    for v in metrics.values():
        assert isinstance(v, float) and torch.isfinite(torch.tensor(v))

    changed = any(
        not torch.equal(p_before, p_after.detach())
        for p_before, p_after in zip(before, policy.parameters(), strict=True)
    )
    assert changed
