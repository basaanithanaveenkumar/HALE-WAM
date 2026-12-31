"""Tests for FPOTrainer and RecordingFPOTrainer."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.fpo.fpo_config import FPOConfig
from Halo_VLA.rl.algorithms.fpo.fpo_policy import FPOPolicy
from Halo_VLA.rl.algorithms.fpo.fpo_trainer import FPOTrainer
from Halo_VLA.rl.algorithms.fpo.recording_fpo_trainer import RecordingFPOTrainer
from Halo_VLA.rl.policy.critic import Critic
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode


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


def _build_components(
    obs_dim: int = 6, act_dim: int = 3, num_steps: int = 4
) -> tuple[_TinyVelocityActor, Critic, FPOConfig]:
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    critic = Critic(obs_dim=obs_dim)
    cfg = FPOConfig(
        epochs=2,
        batch_size=8,
        lr=1e-2,
        critic_lr=1e-2,
        num_flow_steps=num_steps,
        num_cfm_samples=4,
        target_kl=None,
        critic_warmup=0,
        seed=42,
    )
    return actor, critic, cfg


def _make_episodes(
    actor: _TinyVelocityActor,
    *,
    num_episodes: int = 2,
    steps: int = 6,
    obs_dim: int = 6,
    zero_reward: bool = False,
) -> list[Episode]:
    rng = np.random.default_rng(11)
    policy = FPOPolicy(actor, num_flow_steps=actor.num_steps)
    episodes: list[Episode] = []
    for ep_idx in range(num_episodes):
        if zero_reward:
            obs_np = np.zeros((steps, obs_dim), dtype=np.float32)
            last_obs = np.zeros((obs_dim,), dtype=np.float32)
            rewards = np.zeros((steps,), dtype=np.float32)
        else:
            obs_np = rng.standard_normal((steps, obs_dim)).astype(np.float32)
            last_obs = rng.standard_normal((obs_dim,)).astype(np.float32)
            rewards = rng.uniform(0.0, 1.0, size=(steps,)).astype(np.float32)
        with torch.no_grad():
            gens = [torch.Generator().manual_seed(ep_idx * 100 + i) for i in range(steps)]
            act_t, lp_t, extras = policy.sample_with_extras(
                torch.from_numpy(obs_np), explore=True, generators=gens
            )
        episodes.append(
            Episode(
                obs=obs_np,
                last_obs=last_obs,
                act=act_t.numpy(),
                log_prob=lp_t.numpy(),
                reward=rewards,
                terminated=False,
                extras={"base_noise": extras["base_noise"].numpy()},
            )
        )
    return episodes


def test_fpo_registered_in_algorithms() -> None:
    """FPOTrainer is registered under 'fpo' in ALGORITHMS."""
    assert "fpo" in ALGORITHMS
    assert ALGORITHMS.get("fpo") is FPOTrainer


def test_fpo_trainer_update_modifies_actor_and_critic() -> None:
    """update() modifies both actor and critic parameters."""
    torch.manual_seed(0)
    actor, critic, cfg = _build_components()
    trainer = FPOTrainer(actor=actor, critic=critic, pool=None, config=cfg)
    episodes = _make_episodes(actor)

    actor_before = copy.deepcopy(actor.state_dict())
    critic_before = copy.deepcopy(critic.state_dict())

    critic_loss, clip_frac = trainer.update(episodes, train_actor=True)

    assert np.isfinite(critic_loss)
    assert 0.0 <= clip_frac <= 1.0
    assert any(not torch.allclose(actor_before[k], v) for k, v in actor.state_dict().items())
    assert any(not torch.allclose(critic_before[k], v) for k, v in critic.state_dict().items())


def test_fpo_trainer_zero_variance_advantage_skips_actor_drift() -> None:
    """Zero-variance advantages leave actor weights unchanged."""
    torch.manual_seed(1)
    actor, critic, cfg = _build_components()
    with torch.no_grad():
        for p in critic.parameters():
            p.zero_()
    trainer = FPOTrainer(actor=actor, critic=critic, pool=None, config=cfg)
    episodes = _make_episodes(actor, zero_reward=True)

    actor_before = copy.deepcopy(actor.state_dict())
    trainer.update(episodes, train_actor=True)

    for k, v in actor.state_dict().items():
        assert torch.allclose(actor_before[k], v)


def test_fpo_trainer_state_dict_round_trip() -> None:
    """state_dict() and load_state_dict() restore actor and critic weights exactly."""
    torch.manual_seed(2)
    actor, critic, cfg = _build_components()
    trainer = FPOTrainer(actor=actor, critic=critic, pool=None, config=cfg)
    episodes = _make_episodes(actor)
    trainer.update(episodes, train_actor=True)

    saved = copy.deepcopy(trainer.state_dict())

    with torch.no_grad():
        for p in actor.parameters():
            p.add_(1.0)
        for p in critic.parameters():
            p.add_(1.0)

    trainer.load_state_dict(saved)
    restored = trainer.state_dict()
    for k, v in saved["actor"].items():
        assert torch.allclose(v, restored["actor"][k])
    for k, v in saved["critic"].items():
        assert torch.allclose(v, restored["critic"][k])


def test_recording_fpo_trainer_records_history_and_diagnostics() -> None:
    """RecordingFPOTrainer populates history and FlowRLDiagnosticsMetric."""
    torch.manual_seed(3)
    actor, critic, cfg = _build_components()
    trainer = RecordingFPOTrainer(actor=actor, critic=critic, pool=None, config=cfg)
    episodes = _make_episodes(actor)

    trainer.update(episodes, train_actor=True)

    assert len(trainer.history) == 1
    assert isinstance(trainer.history[0], dict)
    diag_metrics = [
        v for v in trainer.__dict__.values() if isinstance(v, FlowRLDiagnosticsMetric)
    ]
    assert len(diag_metrics) >= 1
    computed = diag_metrics[0].compute()
    assert len(computed) > 0
