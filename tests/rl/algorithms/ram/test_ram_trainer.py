"""Tests for RAMTrainer and RecordingRAMTrainer."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.ram.ram_config import RAMConfig
from Halo_VLA.rl.algorithms.ram.ram_policy import RAMPolicy
from Halo_VLA.rl.algorithms.ram.ram_trainer import RAMTrainer
from Halo_VLA.rl.algorithms.ram.recording_ram_trainer import RecordingRAMTrainer
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode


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


@dataclass
class _StubJudgedEpisode(Episode):
    """Lightweight Episode with JudgedEpisode attributes for RecordingRAMTrainer."""

    judge_score: float = 0.0
    final_lift_cm: float = 0.0
    max_lift_cm: float = 0.0


def _make_episodes(
    policy: RAMPolicy,
    rewards: list[float],
    obs_dim: int = 6,
    steps: int = 3,
) -> list[_StubJudgedEpisode]:
    episodes: list[_StubJudgedEpisode] = []
    for idx, r_val in enumerate(rewards):
        obs = torch.randn(steps, obs_dim)
        gen = torch.Generator().manual_seed(50 + idx)
        with torch.no_grad():
            act, log_prob, extras = policy.sample_with_extras(obs, explore=True, generators=gen)
        reward_arr = np.zeros(steps, dtype=np.float32)
        reward_arr[-1] = r_val
        episodes.append(
            _StubJudgedEpisode(
                obs=obs.numpy(),
                last_obs=np.zeros(obs_dim, dtype=np.float32),
                act=act.numpy(),
                log_prob=log_prob.numpy(),
                reward=reward_arr,
                terminated=r_val > 0.5,
                extras=extras,
                judge_score=float(r_val),
                final_lift_cm=float(r_val * 5.0),
                max_lift_cm=float(r_val * 6.0),
            )
        )
    return episodes


def test_ram_registered_in_algorithms() -> None:
    """RAMTrainer is registered under 'ram' in ALGORITHMS."""
    assert "ram" in ALGORITHMS
    assert ALGORITHMS.get("ram") is RAMTrainer


def test_supervised_regression_update_modifies_actor_and_keeps_ref_frozen() -> None:
    """update() updates actor weights via supervised regression while ref_actor stays frozen."""
    torch.manual_seed(0)
    cfg = RAMConfig(
        prompts_per_iteration=1,
        group_size=4,
        epochs=2,
        batch_size=8,
        lr=1e-2,
        num_flow_steps=4,
        num_time_samples=2,
    )
    actor = _TinyVelocityActor()
    trainer = RAMTrainer(actor=actor, pool=None, config=cfg)
    policy = RAMPolicy(actor, num_flow_steps=4)

    before_actor = [p.detach().clone() for p in actor.parameters()]
    before_ref = [p.detach().clone() for p in trainer.ref_actor.parameters()]

    episodes = _make_episodes(policy, rewards=[0.0, 0.3, 0.7, 1.0])
    metrics = trainer.update(episodes)
    assert isinstance(metrics, dict)
    assert "loss" in metrics

    after_actor = list(actor.parameters())
    after_ref = list(trainer.ref_actor.parameters())
    assert any(not torch.allclose(a, b) for a, b in zip(before_actor, after_actor))
    assert all(torch.allclose(a, b) for a, b in zip(before_ref, after_ref))


def test_state_dict_round_trip() -> None:
    """state_dict() and load_state_dict() faithfully restore RAMTrainer state."""
    torch.manual_seed(1)
    cfg = RAMConfig(
        prompts_per_iteration=1,
        group_size=4,
        epochs=1,
        batch_size=8,
        lr=1e-2,
        num_flow_steps=4,
        num_time_samples=2,
    )
    actor = _TinyVelocityActor()
    trainer = RAMTrainer(actor=actor, pool=None, config=cfg)
    policy = RAMPolicy(actor, num_flow_steps=4)
    trainer.update(_make_episodes(policy, rewards=[0.0, 0.2, 0.8, 1.0]))

    saved = copy.deepcopy(trainer.state_dict())

    actor_restored = _TinyVelocityActor()
    trainer_restored = RAMTrainer(actor=actor_restored, pool=None, config=cfg)
    trainer_restored.load_state_dict(saved)

    for p1, p2 in zip(actor.parameters(), actor_restored.parameters()):
        assert torch.allclose(p1, p2)
    for r1, r2 in zip(trainer.ref_actor.parameters(), trainer_restored.ref_actor.parameters()):
        assert torch.allclose(r1, r2)


def test_recording_ram_trainer_records_history_and_diagnostics() -> None:
    """RecordingRAMTrainer records history and uses FlowRLDiagnosticsMetric."""
    torch.manual_seed(2)
    cfg = RAMConfig(
        prompts_per_iteration=1,
        group_size=4,
        epochs=1,
        batch_size=8,
        lr=1e-3,
        num_flow_steps=4,
        num_time_samples=2,
    )
    actor = _TinyVelocityActor()
    trainer = RecordingRAMTrainer(actor=actor, pool=None, config=cfg)
    policy = RAMPolicy(actor, num_flow_steps=4)

    episodes = _make_episodes(policy, rewards=[0.0, 0.3, 0.7, 1.0])
    trainer.update(episodes)

    assert len(trainer.history) == 1
    has_diag_metric = any(
        isinstance(val, FlowRLDiagnosticsMetric) for val in vars(trainer).values()
    )
    assert has_diag_metric
