"""Clipped PPO, starting from a behaviour-cloned checkpoint."""

from __future__ import annotations

import time

import numpy as np
import torch
from loguru import logger

from Halo_VLA.rl.bimanual.config.ppo_config import PPOConfig
from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.bimanual.policy.critic import Critic
from Halo_VLA.rl.bimanual.policy.policy_checkpoint import PolicyCheckpoint
from Halo_VLA.rl.bimanual.ppo.advantage_estimator import AdvantageEstimator
from Halo_VLA.rl.bimanual.rollout.episode import Episode
from Halo_VLA.rl.bimanual.rollout.rollout_pool import RolloutPool


class PPOTrainer:
    """Alternates rollout collection and PPO updates, saving to ``config.checkpoint``."""

    def __init__(self, actor: Actor, critic: Critic, pool: RolloutPool, config: PPOConfig) -> None:
        self.actor = actor
        self.critic = critic
        self.pool = pool
        self.config = config
        self.advantages = AdvantageEstimator(config.gamma, config.gae_lambda)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), config.lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), config.critic_lr)

    def train(self) -> None:
        """Run ``config.iterations`` iterations."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        started = time.time()
        for iteration in range(cfg.iterations):
            # 1. Fresh episodes with the current policy; seeds are never reused.
            first = iteration * cfg.episodes_per_iteration
            seeds = list(range(first, first + cfg.episodes_per_iteration))
            episodes = self.pool.collect(self.actor, seeds, explore=True)
            # 2. Update. In the first iterations only the critic moves.
            warmup = iteration < cfg.critic_warmup
            critic_loss, clip_fraction = self.update(episodes, train_actor=not warmup)
            logger.info(
                "iter {:3d} | train success {:5.1%} | critic loss {:.4f} | clipfrac {:.2f} | std {:.3f} | {}{:.0f}s",
                iteration, np.mean([e.success for e in episodes]), critic_loss, clip_fraction,
                self.actor.log_std.exp().mean().item(),
                "(actor frozen, critic warm-up) " if warmup else "", time.time() - started,
            )
            # 3. Save regularly and at the end.
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                PolicyCheckpoint.save(cfg.checkpoint, self.actor, self.critic)

    def update(self, episodes: list[Episode], train_actor: bool) -> tuple[float, float]:
        """PPO epochs on one batch of episodes -> last critic loss and clip fraction."""
        cfg = self.config
        obs, act, old_log_prob, advantage, returns = self._batch(episodes)
        critic_loss, clip_fraction = 0.0, 0.0
        for _ in range(cfg.epochs):
            for batch in torch.randperm(len(obs)).split(cfg.batch_size):
                loss_c = ((self.critic(obs[batch]) - returns[batch]) ** 2).mean()
                self.critic_optimizer.zero_grad()
                loss_c.backward()
                self.critic_optimizer.step()

                log_prob = self.actor.distribution(obs[batch]).log_prob(act[batch]).sum(-1)  # [b]
                ratio = (log_prob - old_log_prob[batch]).exp()  # [b]
                if train_actor:
                    clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)  # [b]
                    loss_a = -torch.min(ratio * advantage[batch], clipped * advantage[batch]).mean()
                    self.actor_optimizer.zero_grad()
                    loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                    self.actor_optimizer.step()
                critic_loss = loss_c.item()
                clip_fraction = ((ratio - 1).abs() > cfg.clip).float().mean().item()
        return critic_loss, clip_fraction

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Join the episodes into tensors ``obs, act, log_prob, advantage, returns``."""
        advantages, returns = [], []
        for episode in episodes:
            with torch.no_grad():
                stacked = np.vstack([episode.obs, episode.last_obs[None]])  # [T+1, O]
                value = self.critic(torch.from_numpy(stacked)).numpy()  # [T+1]
            advantage, target = self.advantages.estimate(episode.reward, value, episode.terminated)
            advantages.append(advantage)
            returns.append(target)

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32)

        advantage = join(advantages)
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return (join([e.obs for e in episodes]), join([e.act for e in episodes]),
                join([e.log_prob for e in episodes]), advantage, join(returns))
