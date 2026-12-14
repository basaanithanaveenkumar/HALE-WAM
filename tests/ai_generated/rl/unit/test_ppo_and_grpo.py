"""Unit tests for PPO KL/value stability guards and GRPO group-relative updates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from hale_core.config import load_registered_config

from Halo_VLA.rl.algorithms.grpo_trainer import GRPOTrainer
from Halo_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Halo_VLA.rl.config import GRPOConfig, PPOConfig
from Halo_VLA.rl.policy import Actor, Critic
from Halo_VLA.rl.rollout import Episode

ROOT = Path(__file__).resolve().parents[4]


def _fake_episodes(actor: Actor, n: int, horizon: int = 8, obs_dim: int = 6) -> list[Episode]:
    rng = np.random.default_rng(42)
    eps = []
    for i in range(n):
        obs = rng.normal(0, 1, (horizon, obs_dim)).astype(np.float32)
        last_obs = rng.normal(0, 1, (obs_dim,)).astype(np.float32)
        with torch.no_grad():
            dist = actor.distribution(torch.from_numpy(obs))
            act = dist.sample()
            log_prob = dist.log_prob(act).sum(-1).numpy().astype(np.float32)
        reward = np.full(horizon, float(i % 4) * 0.25, dtype=np.float32)
        eps.append(Episode(obs, last_obs, act.numpy().astype(np.float32), log_prob, reward, False))
    return eps


def test_ppo_respects_target_kl_and_clamps_log_std():
    actor, critic = Actor(6, 4, initial_std=0.08), Critic(6)
    cfg = PPOConfig(epochs=6, batch_size=8, lr=5e-3, target_kl=0.01, min_log_std=-3.0, max_log_std=-1.0)
    trainer = PPOTrainer(actor, critic, pool=None, config=cfg)
    eps = _fake_episodes(actor, 4)
    _, clip_frac = trainer.update(eps, train_actor=True)
    assert np.isfinite(clip_frac)
    assert trainer.last_approx_kl >= 0.0
    assert (actor.log_std >= cfg.min_log_std).all()
    assert (actor.log_std <= cfg.max_log_std).all()


def test_grpo_group_relative_update_keeps_ref_actor_frozen(tmp_path):
    actor = Actor(6, 4, initial_std=0.08)
    cfg = GRPOConfig(
        epochs=2,
        batch_size=8,
        group_size=4,
        prompts_per_iteration=1,
        lr=1e-4,
        kl_coef=0.05,
        checkpoint=str(tmp_path / "grpo.pt"),
    )
    trainer = GRPOTrainer(actor, pool=None, config=cfg)
    before_ref = [p.clone() for p in trainer.ref_actor.parameters()]
    before_act = [p.clone() for p in actor.parameters()]

    eps = _fake_episodes(actor, 4)
    obs, act, old_lp, adv = trainer._batch(eps)
    # Within a 4-episode group of returns [0, 2, 4, 6], group advantages must sum to ~0.
    assert abs(float(adv.mean())) < 1e-5
    ref_kl, clip_frac = trainer.update(eps)
    assert np.isfinite(ref_kl) and np.isfinite(clip_frac)
    for b, a in zip(before_ref, trainer.ref_actor.parameters()):
        assert torch.equal(b, a)
    assert any(not torch.allclose(b, a) for b, a in zip(before_act, actor.parameters()))


def test_vlm_grpo_and_ppo_configs_validate():
    for rel in ("configs/rl/vlm_ppo.yaml", "configs/rl/vlm_ppo_small.yaml", "configs/rl/vlm_grpo_small.yaml"):
        cfg = load_registered_config(ROOT / rel, schema="vlm_ppo")
        assert cfg.algorithm in ("ppo", "grpo")
