"""GRPO (Group Relative Policy Optimization) for critic-free VLM-rewarded simulation."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from loguru import logger

from Navik_VLA.rl.config.grpo_config import GRPOConfig
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.rollout.episode import Episode
from Navik_VLA.rl.rollout.rollout_pool import RolloutPool


class GRPOTrainer:
    """Optimizes a Gaussian policy via group-relative return normalization and ref-policy KL."""

    def __init__(self, actor: Actor, pool: RolloutPool, config: GRPOConfig) -> None:
        self.actor = actor
        self.ref_actor = copy.deepcopy(actor).eval().requires_grad_(False)
        self.pool = pool
        self.config = config
        self.optimizer = torch.optim.Adam(actor.parameters(), config.lr)
        self.last_approx_kl: float = 0.0
        self.last_ref_kl: float = 0.0

    def train(self) -> None:
        """Run ``config.iterations`` GRPO iterations."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        started = time.time()
        for iteration in range(cfg.iterations):
            prompt_start = iteration * cfg.prompts_per_iteration
            env_seeds = [
                prompt_start + p
                for p in range(cfg.prompts_per_iteration)
                for _ in range(cfg.group_size)
            ]
            noise_start = iteration * len(env_seeds)
            noise_seeds = list(range(noise_start, noise_start + len(env_seeds)))
            episodes = self.pool.collect(self.actor, env_seeds, explore=True, noise_seeds=noise_seeds)
            ref_kl, clip_frac = self.update(episodes)
            logger.info(
                "GRPO iter {:3d} | train success {:5.1%} | ref_kl {:.4f} | clipfrac {:.2f} | std {:.3f} | {:.0f}s",
                iteration,
                np.mean([e.success for e in episodes]),
                ref_kl,
                clip_frac,
                self.actor.log_std.exp().mean().item(),
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(
                    {"actor": self.actor.state_dict(), "obs_dim": self.actor.mu.numel(), "act_dim": self.actor.log_std.numel()},
                    cfg.checkpoint,
                )

    def update(self, episodes: list[Episode]) -> tuple[float, float]:
        """Group-normalize rewards per group of ``config.group_size`` episodes and step policy."""
        cfg = self.config
        obs, act, old_log_prob, advantage = self._batch(episodes)
        clip_fractions: list[float] = []
        ref_kls: list[float] = []
        kls: list[float] = []
        stop_epochs = False

        for _ in range(cfg.epochs):
            if stop_epochs:
                break
            for batch in torch.randperm(len(obs), device=obs.device).split(cfg.batch_size):
                dist = self.actor.distribution(obs[batch])
                with torch.no_grad():
                    ref_dist = self.ref_actor.distribution(obs[batch])
                log_prob = dist.log_prob(act[batch]).sum(-1)
                log_ratio = log_prob - old_log_prob[batch]
                ratio = log_ratio.exp()
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip).float().mean().item())
                clip_fractions.append(clip_frac)
                kls.append(approx_kl)

                if cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl:
                    stop_epochs = True
                    break

                clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
                pg_loss = -torch.min(ratio * advantage[batch], clipped * advantage[batch]).mean()
                kl_ref = torch.distributions.kl_divergence(dist, ref_dist).sum(-1).mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = pg_loss + cfg.kl_coef * kl_ref - cfg.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    self.actor.log_std.clamp_(cfg.min_log_std, cfg.max_log_std)
                ref_kls.append(float(kl_ref.item()))

        self.last_approx_kl = float(np.mean(kls)) if kls else 0.0
        self.last_ref_kl = float(np.mean(ref_kls)) if ref_kls else 0.0
        return self.last_ref_kl, (float(np.mean(clip_fractions)) if clip_fractions else 0.0)

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Broadcast group-relative episode return advantages across timesteps."""
        device = next(self.actor.parameters()).device
        g_size = self.config.group_size
        ep_returns = np.array([float(ep.reward.sum()) for ep in episodes], dtype=np.float32)
        advantages: list[np.ndarray] = []
        for start in range(0, len(episodes), g_size):
            group_r = ep_returns[start : start + g_size]
            mean_r = float(group_r.mean())
            std_r = float(group_r.std()) + 1e-8
            for ep, r in zip(episodes[start : start + g_size], group_r):
                adv = np.full(len(ep.reward), (r - mean_r) / std_r, dtype=np.float32)
                advantages.append(adv)

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)

        return (
            join([e.obs for e in episodes]),
            join([e.act for e in episodes]),
            join([e.log_prob for e in episodes]),
            join(advantages),
        )
