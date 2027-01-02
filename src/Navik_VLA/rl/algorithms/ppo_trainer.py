"""Clipped PPO, starting from a behaviour-cloned checkpoint."""

from __future__ import annotations

from contextlib import nullcontext
import time

import numpy as np
import torch
from loguru import logger

from Navik_VLA.rl.algorithms.advantage_estimator import AdvantageEstimator
from Navik_VLA.rl.config.ppo_config import PPOConfig
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.policy.critic import Critic
from Navik_VLA.rl.policy.policy_checkpoint import PolicyCheckpoint
from Navik_VLA.rl.rollout.episode import Episode
from Navik_VLA.rl.rollout.rollout_pool import RolloutPool


class PPOTrainer:
    """Alternates rollout collection and Clipped PPO updates with KL & value guards."""

    def __init__(self, actor: Actor, critic: Critic, pool: RolloutPool, config: PPOConfig) -> None:
        self.actor = actor
        self.critic = critic
        self.pool = pool
        self.config = config
        self.advantages = AdvantageEstimator(config.gamma, config.gae_lambda)
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), config.lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), config.critic_lr)
        self.last_approx_kl: float = 0.0

    def train(self) -> None:
        """Run ``config.iterations`` iterations."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        started = time.time()
        for iteration in range(cfg.iterations):
            # 1. Fresh episodes with the current policy; seeds are never reused.
            first = cfg.seed + iteration * cfg.episodes_per_iteration
            seeds = list(range(first, first + cfg.episodes_per_iteration))
            episodes = self.pool.collect(self.actor, seeds, explore=True)
            # 2. Update. In the first iterations only the critic moves.
            warmup = iteration < cfg.critic_warmup
            critic_loss, clip_fraction = self.update(episodes, train_actor=not warmup)
            logger.info(
                "iter {:3d} | train success {:5.1%} | critic loss {:.4f} | clipfrac {:.2f} | kl {:.4f} | std {:.3f} | {}{:.0f}s",
                iteration,
                np.mean([e.success for e in episodes]),
                critic_loss,
                clip_fraction,
                self.last_approx_kl,
                self.actor.log_std.exp().mean().item(),
                "(actor frozen, critic warm-up) " if warmup else "",
                time.time() - started,
            )
            # 3. Save regularly and at the end.
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                PolicyCheckpoint.save(cfg.checkpoint, self.actor, self.critic)

    def update(self, episodes: list[Episode], train_actor: bool) -> tuple[float, float]:
        """PPO epochs on one batch of episodes -> mean critic loss and clip fraction."""
        cfg = self.config
        obs, act, old_log_prob, advantage, returns, old_values = self._batch(episodes)
        critic_losses: list[float] = []
        clip_fractions: list[float] = []
        kls: list[float] = []
        target_kl = getattr(cfg, "target_kl", None)
        clip_vloss = getattr(cfg, "clip_vloss", True)
        ent_coef = getattr(cfg, "ent_coef", 0.005)
        vf_coef = getattr(cfg, "vf_coef", 0.5)
        min_log_std = getattr(cfg, "min_log_std", -4.0)
        max_log_std = getattr(cfg, "max_log_std", -0.5)

        stop_epochs = False
        effective_train_actor = train_actor
        if effective_train_actor and float(advantage.abs().max().item()) < 1e-7:
            logger.warning(
                "PPO batch has zero reward variance; skipping actor update to preserve BC policy"
            )
            effective_train_actor = False  # never drift actor on pure critic/entropy noise

        for _ in range(cfg.epochs):
            if stop_epochs:
                break
            for batch in torch.randperm(len(obs), device=obs.device).split(cfg.batch_size):
                v_pred = self.critic(obs[batch])
                if clip_vloss:
                    v_clipped = old_values[batch] + torch.clamp(v_pred - old_values[batch], -cfg.clip, cfg.clip)
                    loss_c = vf_coef * torch.max(
                        (v_pred - returns[batch]) ** 2,
                        (v_clipped - returns[batch]) ** 2,
                    ).mean()
                else:
                    loss_c = vf_coef * ((v_pred - returns[batch]) ** 2).mean()
                self.critic_optimizer.zero_grad()
                loss_c.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()

                use_bf16 = obs.device.type == "cuda" and torch.cuda.is_bf16_supported()
                if not effective_train_actor:
                    actor_ctx = torch.no_grad()
                elif use_bf16:
                    actor_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
                else:
                    actor_ctx = nullcontext()  # avoid CUDA autocast on CPU-only runs
                with actor_ctx:
                    dist = self.actor.distribution(obs[batch])
                log_prob = dist.log_prob(act[batch]).sum(-1)  # [b]
                log_ratio = log_prob - old_log_prob[batch]    # [b]
                ratio = log_ratio.exp()                       # [b]
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip).float().mean().item())
                critic_losses.append(float(loss_c.item()))
                clip_fractions.append(clip_frac)

                if effective_train_actor:
                    if target_kl is not None and (not np.isfinite(approx_kl) or approx_kl > 1.5 * target_kl):
                        kls.append(approx_kl)
                        stop_epochs = True
                        break
                    prev_actor_state = {
                        k: v.detach().clone() for k, v in self.actor.state_dict().items()
                    }  # snapshot actor weights for post-step KL rollback
                    prev_opt_raw = self.actor_optimizer.state_dict()  # single state_dict snapshot per minibatch
                    prev_opt_state = {
                        "state": {
                            pid: {
                                k: (v.detach().clone() if torch.is_tensor(v) else v)
                                for k, v in pstate.items()
                            }
                            for pid, pstate in prev_opt_raw["state"].items()
                        },
                        "param_groups": [dict(g) for g in prev_opt_raw["param_groups"]],
                    }  # snapshot Adam moments so rolled-back steps never leak momentum
                    clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)  # [b]
                    pg_loss = -torch.min(ratio * advantage[batch], clipped * advantage[batch]).mean()
                    entropy = dist.entropy().sum(-1).mean()
                    loss_a = pg_loss - ent_coef * entropy
                    self.actor_optimizer.zero_grad()
                    loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                    self.actor_optimizer.step()
                    with torch.no_grad():
                        post_ctx = (
                            torch.autocast("cuda", dtype=torch.bfloat16)
                            if use_bf16
                            else nullcontext()
                        )  # avoid CUDA autocast on CPU-only runs
                        self.actor.log_std.clamp_(min_log_std, max_log_std)
                        with post_ctx:
                            post_dist = self.actor.distribution(obs[batch])
                        post_lp = post_dist.log_prob(act[batch]).sum(-1)  # [b]
                        post_lr = post_lp - old_log_prob[batch]           # [b]
                        post_ratio = post_lr.exp()                        # [b]
                        post_kl = float(((post_ratio - 1.0) - post_lr).mean().item())
                    kls.append(post_kl)
                    if target_kl is not None and (not np.isfinite(post_kl) or post_kl > 4.0 * target_kl):
                        self.actor.load_state_dict(prev_actor_state)  # rollback destructive weights
                        self.actor_optimizer.load_state_dict(prev_opt_state)  # rollback Adam moments
                        logger.warning(
                            "PPO post-step KL {:.4f} exceeded 4x target_kl {:.4f}; rolled back actor step",
                            post_kl,
                            target_kl,
                        )
                        stop_epochs = True
                        break
                else:
                    kls.append(approx_kl)

        self.last_approx_kl = float(np.mean(kls)) if kls else 0.0
        mean_critic = float(np.mean(critic_losses)) if critic_losses else 0.0
        mean_clip = float(np.mean(clip_fractions)) if clip_fractions else 0.0
        return mean_critic, mean_clip

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Join the episodes into tensors ``obs, act, log_prob, advantage, returns, old_values``."""
        device = next(self.actor.parameters()).device
        critic_device = next(self.critic.parameters()).device
        advantages, returns, old_vals = [], [], []
        for episode in episodes:
            with torch.no_grad():
                stacked = np.vstack([episode.obs, episode.last_obs[None]])  # [T+1, O]
                value = self.critic(torch.from_numpy(stacked).to(critic_device)).cpu().numpy()  # [T+1]
            advantage, target = self.advantages.estimate(episode.reward, value, episode.terminated)
            advantages.append(advantage)
            returns.append(target)
            old_vals.append(value[:-1].astype(np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)

        advantage = join(advantages)
        raw_rewards = np.concatenate([e.reward for e in episodes])
        ep_totals = np.array([float(np.sum(e.reward)) for e in episodes], dtype=np.float64)
        no_step_signal = float(np.std(raw_rewards)) < 1e-4 and float(np.max(np.abs(raw_rewards))) < 1e-3
        no_episode_signal = float(np.ptp(ep_totals)) < 1e-5 and float(np.max(np.abs(ep_totals))) < 1e-3
        if no_step_signal or no_episode_signal:
            # Avoid amplifying sub-millimeter resting jitter or critic noise when no rollout progresses.
            advantage = torch.zeros_like(advantage)
        else:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return (
            join([e.obs for e in episodes]),
            join([e.act for e in episodes]),
            join([e.log_prob for e in episodes]),
            advantage,
            join(returns),
            join(old_vals),
        )
