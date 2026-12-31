"""Tests for PiRLTrainer and RecordingPiRLTrainer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_policy import PiRLPolicy
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_trainer import PiRLTrainer
from Halo_VLA.rl.algorithms.pi_rl.recording_pi_rl_trainer import RecordingPiRLTrainer
from Halo_VLA.rl.policy.critic import Critic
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


def _make_plain_episodes(
    policy: PiRLPolicy,
    rewards: list[float],
    obs_dim: int = 6,
    steps: int = 4,
) -> list[Episode]:
    episodes: list[Episode] = []
    for idx, r_val in enumerate(rewards):
        obs = torch.randn(steps, obs_dim)
        gens = [torch.Generator().manual_seed(100 * idx + s) for s in range(steps)]
        with torch.no_grad():
            act, log_prob, extras = policy.sample_with_extras(obs, explore=True, generators=gens)
        reward_arr = np.full(steps, r_val, dtype=np.float32)
        episodes.append(
            Episode(
                obs=obs.numpy(),
                last_obs=np.zeros(obs_dim, dtype=np.float32),
                act=act.numpy(),
                log_prob=log_prob.numpy(),
                reward=reward_arr,
                terminated=r_val > 0.5,
                extras={"chain": extras["chain"].numpy()},
            )
        )
    return episodes


def test_pi_rl_registered_in_algorithms() -> None:
    """PiRLTrainer is registered under 'pi_rl' in ALGORITHMS."""
    assert "pi_rl" in ALGORITHMS
    assert ALGORITHMS.get("pi_rl") is PiRLTrainer


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_pi_rl_trainer_updates_in_both_modes(mode: str) -> None:
    """update() runs PPO epochs and modifies policy and critic weights in both modes."""
    torch.manual_seed(0)
    obs_dim, act_dim, num_steps = 6, 4, 4
    cfg = PiRLConfig(
        mode=mode,  # type: ignore[arg-type]
        num_flow_steps=num_steps,
        eval_steps=num_steps,
        epochs=2,
        batch_size=8,
        lr=1e-2,
        critic_lr=1e-2,
        noise_lr=1e-2,
        target_kl=None,
    )
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    policy = PiRLPolicy(actor, config=cfg)
    critic = Critic(obs_dim=obs_dim)
    trainer = PiRLTrainer(policy=policy, critic=critic, pool=None, config=cfg)

    before_actor = [p.detach().clone() for p in actor.parameters()]
    before_critic = [p.detach().clone() for p in critic.parameters()]

    episodes = _make_plain_episodes(policy, rewards=[-1.0, 0.0, 0.5, 1.5], obs_dim=obs_dim)
    critic_loss, clip_frac = trainer.update(episodes, train_actor=True)

    assert np.isfinite(critic_loss)
    assert np.isfinite(clip_frac)
    assert any(not torch.allclose(a, b) for a, b in zip(before_actor, actor.parameters()))
    assert any(not torch.allclose(a, b) for a, b in zip(before_critic, critic.parameters()))


def test_pi_rl_trainer_zero_variance_guard() -> None:
    """Zero-variance advantages do not produce NaNs or explode actor weights."""
    torch.manual_seed(1)
    obs_dim, act_dim, num_steps = 6, 4, 4
    cfg = PiRLConfig(
        mode="flow_sde",
        num_flow_steps=num_steps,
        eval_steps=num_steps,
        epochs=1,
        batch_size=8,
        ent_coef=0.0,
        kl_coef=0.0,
        target_kl=None,
    )
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    policy = PiRLPolicy(actor, config=cfg)
    critic = Critic(obs_dim=obs_dim)
    with torch.no_grad():
        for p in critic.parameters():
            p.zero_()
    trainer = PiRLTrainer(policy=policy, critic=critic, pool=None, config=cfg)

    episodes = _make_plain_episodes(policy, rewards=[0.0, 0.0], obs_dim=obs_dim, steps=4)
    critic_loss, clip_frac = trainer.update(episodes, train_actor=True)

    assert np.isfinite(critic_loss)
    assert np.isfinite(clip_frac)
    assert all(torch.isfinite(p).all() for p in actor.parameters())


def test_pi_rl_trainer_state_dict_round_trip() -> None:
    """state_dict / load_state_dict restores policy and critic parameters exactly."""
    torch.manual_seed(2)
    obs_dim, act_dim, num_steps = 6, 4, 4
    cfg = PiRLConfig(mode="flow_noise", num_flow_steps=num_steps, eval_steps=num_steps, epochs=1, batch_size=8)

    actor_a = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    policy_a = PiRLPolicy(actor_a, config=cfg)
    critic_a = Critic(obs_dim=obs_dim)
    trainer_a = PiRLTrainer(policy=policy_a, critic=critic_a, pool=None, config=cfg)

    episodes = _make_plain_episodes(policy_a, rewards=[0.1, 0.9], obs_dim=obs_dim)
    trainer_a.update(episodes, train_actor=True)
    saved = trainer_a.state_dict()

    actor_b = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    policy_b = PiRLPolicy(actor_b, config=cfg)
    critic_b = Critic(obs_dim=obs_dim)
    trainer_b = PiRLTrainer(policy=policy_b, critic=critic_b, pool=None, config=cfg)
    trainer_b.load_state_dict(saved)

    for p_a, p_b in zip(policy_a.parameters(), policy_b.parameters()):
        assert torch.allclose(p_a, p_b, atol=0.0)
    for p_a, p_b in zip(critic_a.parameters(), critic_b.parameters()):
        assert torch.allclose(p_a, p_b, atol=0.0)


def test_recording_pi_rl_trainer_plain_episode_and_diagnostics() -> None:
    """RecordingPiRLTrainer handles plain Episode objects and records history + diagnostics."""
    torch.manual_seed(3)
    obs_dim, act_dim, num_steps = 6, 4, 4
    cfg = PiRLConfig(
        mode="flow_sde",
        num_flow_steps=num_steps,
        eval_steps=num_steps,
        epochs=1,
        batch_size=8,
        target_kl=None,
    )
    actor = _TinyVelocityActor(obs_dim=obs_dim, act_dim=act_dim, num_steps=num_steps)
    policy = PiRLPolicy(actor, config=cfg)
    critic = Critic(obs_dim=obs_dim)
    trainer = RecordingPiRLTrainer(policy=policy, critic=critic, pool=None, config=cfg)

    episodes = _make_plain_episodes(policy, rewards=[0.0, 1.0], obs_dim=obs_dim)
    trainer.update(episodes, train_actor=True)

    assert len(trainer.history) == 1
    assert isinstance(trainer.diagnostics, FlowRLDiagnosticsMetric)
    row = trainer.history[0]
    assert "critic_loss" in row
    assert "clip_fraction" in row
