"""Tests for PPOTrainer flat-reward skipping, KL rollback, and CPU execution.

Covers Spec B requirement 3:
- Flat sub-millimeter resting-height reward jitter (``0.00013``) produces zero advantages
  and skips actor updates completely (actor weights bit-for-bit identical before/after).
- Non-zero rewards with an oversized ``lr`` driving post-step ``post_kl > 4.0 * target_kl``
  roll back BOTH ``actor`` weights/buffers AND ``actor_optimizer`` moments cleanly.
- Works cleanly on CPU without CUDA autocast errors.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pytest
import torch

from Navik_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Navik_VLA.rl.config.ppo_config import PPOConfig
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.policy.critic import Critic
from Navik_VLA.rl.rollout.episode import Episode


class _UnusedPool:
    """Minimal stand-in for RolloutPool when testing PPOTrainer.update() directly."""

    def close(self) -> None:
        return None


def _build_episode(
    actor: Actor,
    obs: np.ndarray,
    act: np.ndarray,
    reward: np.ndarray,
    *,
    last_obs: np.ndarray | None = None,
    terminated: bool = False,
) -> Episode:
    """Create an Episode whose ``log_prob`` matches the current ``actor`` on CPU."""
    obs_t = torch.from_numpy(obs).float()
    act_t = torch.from_numpy(act).float()
    with torch.no_grad():
        log_prob = actor.distribution(obs_t).log_prob(act_t).sum(dim=-1).cpu().numpy()
    if last_obs is None:
        last_obs = obs[-1].copy()
    return Episode(
        obs=obs.astype(np.float32),
        last_obs=last_obs.astype(np.float32),
        act=act.astype(np.float32),
        log_prob=log_prob.astype(np.float32),
        reward=reward.astype(np.float32),
        terminated=terminated,
    )


def _assert_state_dicts_exact(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    """Recursively assert two state dicts (tensors, ints, floats, nested dicts) match exactly."""
    assert set(actual.keys()) == set(expected.keys())
    for key in actual:
        a_val = actual[key]
        e_val = expected[key]
        if isinstance(e_val, torch.Tensor):
            assert isinstance(a_val, torch.Tensor)
            assert torch.equal(a_val, e_val), f"Tensor mismatch at key={key!r}"
        elif isinstance(e_val, dict):
            assert isinstance(a_val, dict)
            _assert_state_dicts_exact(a_val, e_val)
        else:
            assert a_val == e_val, f"Value mismatch at key={key!r}: {a_val!r} != {e_val!r}"


def test_flat_submillimeter_reward_jitter_skips_actor_update_bit_exact() -> None:
    """Spec B.3: 0.00013 resting-height reward jitter yields zero advantages and no actor edit."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    obs_dim, act_dim, horizon = 4, 2, 8

    actor = Actor(obs_dim=obs_dim, act_dim=act_dim)
    critic = Critic(obs_dim=obs_dim)
    config = PPOConfig(
        workers=1,
        iterations=1,
        episodes_per_iteration=2,
        epochs=2,
        batch_size=8,
        lr=1e-2,
        critic_lr=1e-3,
        target_kl=0.03,
        critic_warmup=0,
        seed=0,
    )
    trainer = PPOTrainer(actor, critic, _UnusedPool(), config)  # type: ignore[arg-type]

    # Constant resting observation + sub-millimeter reward jitter (<= 0.00013)
    episodes = [
        _build_episode(
            actor,
            obs=np.zeros((horizon, obs_dim), dtype=np.float32),
            act=rng.normal(size=(horizon, act_dim)).astype(np.float32),
            reward=np.full(horizon, 0.00013, dtype=np.float32),
            terminated=False,
        ),
        _build_episode(
            actor,
            obs=np.zeros((horizon, obs_dim), dtype=np.float32),
            act=rng.normal(size=(horizon, act_dim)).astype(np.float32),
            reward=rng.uniform(0.0, 0.00013, size=horizon).astype(np.float32),
            terminated=False,
        ),
    ]

    actor_before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    trainer.update(episodes, train_actor=True)
    actor_after = actor.state_dict()

    for key, before_tensor in actor_before.items():
        assert torch.equal(actor_after[key], before_tensor), (
            f"Actor state {key!r} changed under flat sub-millimeter reward jitter"
        )


def test_oversized_lr_kl_breach_rolls_back_actor_and_optimizer_moments() -> None:
    """Spec B.3: post_kl > 4.0 * target_kl rolls back actor weights/buffers & optimizer moments."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    obs_dim, act_dim, horizon = 4, 2, 10

    actor = Actor(obs_dim=obs_dim, act_dim=act_dim)
    critic = Critic(obs_dim=obs_dim)
    config = PPOConfig(
        workers=1,
        iterations=1,
        episodes_per_iteration=4,
        epochs=3,
        batch_size=40,
        lr=1e-5,
        critic_lr=1e-3,
        target_kl=0.01,
        clip=0.2,
        critic_warmup=0,
        seed=7,
    )
    trainer = PPOTrainer(actor, critic, _UnusedPool(), config)  # type: ignore[arg-type]

    def _make_nonzero_episodes() -> list[Episode]:
        eps: list[Episode] = []
        for idx in range(4):
            obs = rng.normal(size=(horizon, obs_dim)).astype(np.float32)
            # Sample on-policy actions so the seed lr=1e-4 step stays well within target_kl.
            with torch.no_grad():
                act = actor.distribution(torch.from_numpy(obs).float()).sample().cpu().numpy()
            reward = np.zeros(horizon, dtype=np.float32)
            reward[-1] = 1.0 if idx % 2 == 0 else -1.0
            eps.append(
                _build_episode(
                    actor,
                    obs=obs,
                    act=act,
                    reward=reward,
                    terminated=True,
                )
            )
        return eps

    # Step 1: run one tiny-lr update so actor_optimizer moments (exp_avg, exp_avg_sq, step) exist.
    trainer.update(_make_nonzero_episodes(), train_actor=True)
    assert len(trainer.actor_optimizer.state) > 0

    # Step 2: crank lr way up so a single step drives post_kl > 4.0 * target_kl (0.04).
    for group in trainer.actor_optimizer.param_groups:
        group["lr"] = 5.0

    # Snapshot both actor weights/buffers and populated optimizer state moments at lr=5.0.
    actor_before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    opt_before = copy.deepcopy(trainer.actor_optimizer.state_dict())

    trainer.update(_make_nonzero_episodes(), train_actor=True)

    # Both actor weights/buffers AND optimizer moments must match the pre-breach snapshot.
    _assert_state_dicts_exact(actor.state_dict(), actor_before)
    _assert_state_dicts_exact(trainer.actor_optimizer.state_dict(), opt_before)


def test_first_step_kl_breach_rolls_back_with_empty_optimizer_state() -> None:
    """Spec B.3: rollback on the very first step leaves actor unchanged and optimizer state empty."""
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    obs_dim, act_dim, horizon = 4, 2, 10

    actor = Actor(obs_dim=obs_dim, act_dim=act_dim)
    critic = Critic(obs_dim=obs_dim)
    config = PPOConfig(
        workers=1,
        iterations=1,
        episodes_per_iteration=4,
        epochs=1,
        batch_size=40,
        lr=5.0,
        critic_lr=1e-3,
        target_kl=0.01,
        clip=0.2,
        critic_warmup=0,
        seed=11,
    )
    trainer = PPOTrainer(actor, critic, _UnusedPool(), config)  # type: ignore[arg-type]
    assert trainer.actor_optimizer.state == {}

    episodes: list[Episode] = []
    for idx in range(4):
        obs = rng.normal(size=(horizon, obs_dim)).astype(np.float32)
        with torch.no_grad():
            act = actor.distribution(torch.from_numpy(obs).float()).sample().cpu().numpy()
        reward = np.zeros(horizon, dtype=np.float32)
        reward[-1] = 1.0 if idx % 2 == 0 else -1.0
        episodes.append(_build_episode(actor, obs=obs, act=act, reward=reward, terminated=True))

    actor_before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    opt_before = copy.deepcopy(trainer.actor_optimizer.state_dict())

    trainer.update(episodes, train_actor=True)

    _assert_state_dicts_exact(actor.state_dict(), actor_before)
    _assert_state_dicts_exact(trainer.actor_optimizer.state_dict(), opt_before)
    assert trainer.actor_optimizer.state == {}


@pytest.mark.parametrize("bad_loc", [float("nan"), float("inf")])
def test_nonfinite_post_kl_rolls_back_actor_and_optimizer_moments(
    monkeypatch: pytest.MonkeyPatch,
    bad_loc: float,
) -> None:
    """Spec B.3: non-finite post_kl (NaN/inf) rolls back actor weights and optimizer moments."""
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    obs_dim, act_dim, horizon = 4, 2, 10

    actor = Actor(obs_dim=obs_dim, act_dim=act_dim)
    critic = Critic(obs_dim=obs_dim)
    config = PPOConfig(
        workers=1,
        iterations=1,
        episodes_per_iteration=4,
        epochs=1,
        batch_size=40,
        lr=1e-5,
        critic_lr=1e-3,
        target_kl=0.05,
        clip=0.2,
        critic_warmup=0,
        seed=17,
    )
    trainer = PPOTrainer(actor, critic, _UnusedPool(), config)  # type: ignore[arg-type]

    def _make_episodes() -> list[Episode]:
        eps: list[Episode] = []
        for idx in range(4):
            obs = rng.normal(size=(horizon, obs_dim)).astype(np.float32)
            with torch.no_grad():
                act = actor.distribution(torch.from_numpy(obs).float()).sample().cpu().numpy()
            reward = np.zeros(horizon, dtype=np.float32)
            reward[-1] = 1.0 if idx % 2 == 0 else -1.0
            eps.append(_build_episode(actor, obs=obs, act=act, reward=reward, terminated=True))
        return eps

    # Seed one accepted step so actor_optimizer.state has populated Adam moments.
    trainer.update(_make_episodes(), train_actor=True)
    assert len(trainer.actor_optimizer.state) > 0

    episodes = _make_episodes()
    actor_before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    opt_before = copy.deepcopy(trainer.actor_optimizer.state_dict())

    orig_distribution = actor.distribution

    def _corrupt_post_step_distribution(obs: torch.Tensor) -> torch.distributions.Normal:
        params_changed = any(
            not torch.equal(val.detach(), actor_before[key])
            for key, val in actor.state_dict().items()
        )
        if params_changed:
            loc = torch.full((obs.shape[0], act_dim), bad_loc, dtype=obs.dtype, device=obs.device)
            scale = torch.ones((obs.shape[0], act_dim), dtype=obs.dtype, device=obs.device)
            return torch.distributions.Normal(loc, scale, validate_args=False)
        return orig_distribution(obs)

    monkeypatch.setattr(actor, "distribution", _corrupt_post_step_distribution)
    trainer.update(episodes, train_actor=True)

    _assert_state_dicts_exact(actor.state_dict(), actor_before)
    _assert_state_dicts_exact(trainer.actor_optimizer.state_dict(), opt_before)


def test_update_runs_cleanly_on_cpu_without_cuda_autocast_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec B.3: PPOTrainer.update executes on CPU without CUDA autocast errors or warnings."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    obs_dim, act_dim, horizon = 4, 2, 6

    actor = Actor(obs_dim=obs_dim, act_dim=act_dim)
    critic = Critic(obs_dim=obs_dim)
    config = PPOConfig(
        workers=1,
        iterations=1,
        episodes_per_iteration=2,
        epochs=1,
        batch_size=12,
        lr=1e-4,
        critic_lr=1e-3,
        target_kl=0.05,
        critic_warmup=0,
        seed=13,
    )
    trainer = PPOTrainer(actor, critic, _UnusedPool(), config)  # type: ignore[arg-type]

    episodes = [
        _build_episode(
            actor,
            obs=rng.normal(size=(horizon, obs_dim)).astype(np.float32),
            act=rng.normal(size=(horizon, act_dim)).astype(np.float32),
            reward=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            terminated=True,
        ),
        _build_episode(
            actor,
            obs=rng.normal(size=(horizon, obs_dim)).astype(np.float32),
            act=rng.normal(size=(horizon, act_dim)).astype(np.float32),
            reward=np.zeros(horizon, dtype=np.float32),
            terminated=True,
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        critic_loss, clip_frac = trainer.update(episodes, train_actor=True)

    assert np.isfinite(critic_loss)
    assert np.isfinite(clip_frac)
    for param in actor.parameters():
        assert param.device.type == "cpu"
    for param in critic.parameters():
        assert param.device.type == "cpu"
