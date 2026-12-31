"""Flow Policy Optimization (FPO) trainer with CFM ELBO PPO-clip updates."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from Halo_VLA.rl.algorithms.advantage_estimator import AdvantageEstimator
from Halo_VLA.rl.algorithms.fpo.cfm_ratio_estimator import CFMRatioEstimator
from Halo_VLA.rl.algorithms.fpo.fpo_config import FPOConfig
from Halo_VLA.rl.algorithms.fpo.fpo_policy import FPOPolicy
from Halo_VLA.rl.policy.critic import Critic
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode


class FPOTrainer:
    """PPO-clip trainer for flow-matching actors using CFM ELBO ratio proxies.

    Registered under ``"fpo"`` in :data:`Halo_VLA.rl.registry.ALGORITHMS`.
    """

    def __init__(self, actor: nn.Module, critic: Critic, pool: Any, config: FPOConfig) -> None:
        self.actor = actor
        self.critic = critic
        self.pool = pool
        self.config = config
        self.policy = FPOPolicy(
            actor,
            num_flow_steps=config.num_flow_steps,
            init_noise_std=config.init_noise_std,
        )
        self.advantages = AdvantageEstimator(config.gamma, config.gae_lambda)
        self.ratio_estimator = CFMRatioEstimator(
            num_cfm_samples=config.num_cfm_samples,
            ratio_temperature=config.ratio_temperature,
            max_log_ratio=config.max_log_ratio,
            loss_type=config.loss_type,
            huber_delta=config.huber_delta,
            t_min=config.t_min,
            t_max=config.t_max,
            use_recorded_noise=config.use_recorded_noise,
        )
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), config.lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), config.critic_lr)
        self.old_actor: nn.Module | None = None
        self.last_approx_kl: float = 0.0
        self.last_diagnostics: dict[str, float] = {
            "approx_kl": 0.0,
            "cfm_loss_new": 0.0,
            "cfm_loss_old": 0.0,
            "ratio_mean": 1.0,
            "ratio_std": 0.0,
            "log_ratio_std": 0.0,
        }

    def train(self) -> None:
        """Run ``config.iterations`` collect-and-update FPO iterations."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        started = time.time()
        for iteration in range(cfg.iterations):
            first = cfg.seed + iteration * cfg.episodes_per_iteration
            seeds = list(range(first, first + cfg.episodes_per_iteration))
            episodes = self.pool.collect(self.policy, seeds, explore=True)
            warmup = iteration < cfg.critic_warmup
            critic_loss, clip_fraction = self.update(episodes, train_actor=not warmup)
            logger.info(
                "FPO iter {:3d} | train success {:5.1%} | critic {:.4f} | clipfrac {:.2f} "
                "| kl {:.4f} | cfm_new {:.4f} | cfm_old {:.4f} | {}{:.0f}s",
                iteration,
                np.mean([e.success for e in episodes]),
                critic_loss,
                clip_fraction,
                self.last_approx_kl,
                self.last_diagnostics["cfm_loss_new"],
                self.last_diagnostics["cfm_loss_old"],
                "(actor frozen, critic warm-up) " if warmup else "",
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(self.state_dict(), cfg.checkpoint)

    def _critic_step(
        self,
        obs_b: torch.Tensor,
        returns_b: torch.Tensor,
        old_val_b: torch.Tensor,
    ) -> float:
        """Perform one clipped or unclipped value-function update step."""
        cfg = self.config
        v_pred = self.critic(obs_b)  # [b]
        if cfg.clip_vloss:
            v_delta = torch.clamp(v_pred - old_val_b, -cfg.clip, cfg.clip)  # [b]
            v_clipped = old_val_b + v_delta  # [b]
            err_raw = (v_pred - returns_b) ** 2  # [b]
            err_clip = (v_clipped - returns_b) ** 2  # [b]
            loss_c = cfg.vf_coef * torch.max(err_raw, err_clip).mean()  # []
        else:
            loss_c = cfg.vf_coef * ((v_pred - returns_b) ** 2).mean()  # []
        self.critic_optimizer.zero_grad()
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        return float(loss_c.item())

    def _actor_step(self, ratio: torch.Tensor, adv_b: torch.Tensor) -> None:
        """Maximize PPO-clip surrogate objective using FPO ELBO ratio proxy."""
        cfg = self.config
        clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)  # [b]
        surr_raw = ratio * adv_b  # [b]
        surr_clip = clipped * adv_b  # [b]
        pg_loss = -torch.min(surr_raw, surr_clip).mean()  # []
        self.actor_optimizer.zero_grad()
        pg_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
        self.actor_optimizer.step()

    def update(self, episodes: list[Episode], train_actor: bool = True) -> tuple[float, float]:
        """Run FPO PPO-clip epochs on one batch of episodes."""
        if not episodes:
            raise ValueError("FPOTrainer.update requires at least one episode")
        cfg = self.config
        obs, act, advantage, returns, old_values, base_noise = self._batch(episodes)
        self.old_actor = copy.deepcopy(self.actor).eval().requires_grad_(False)
        effective_train_actor = train_actor
        if effective_train_actor and float(advantage.abs().max().item()) < 1e-7:
            logger.warning("FPO batch has zero reward variance; skipping actor update")
            effective_train_actor = False

        stats: dict[str, list[float]] = {
            "critic_loss": [],
            "clip_fraction": [],
            "approx_kl": [],
            "cfm_loss_new": [],
            "cfm_loss_old": [],
            "ratio_mean": [],
            "ratio_std": [],
            "log_ratio_std": [],
        }
        stop_epochs = False
        for _ in range(cfg.epochs):
            if stop_epochs:
                break
            perm = torch.randperm(len(obs), device=obs.device)  # [N]
            for idx in perm.split(cfg.batch_size):
                critic_val = self._critic_step(obs[idx], returns[idx], old_values[idx])
                stats["critic_loss"].append(critic_val)
                b_noise = base_noise[idx] if base_noise is not None else None
                grad_ctx = torch.enable_grad() if effective_train_actor else torch.no_grad()
                with grad_ctx:
                    est = self.ratio_estimator.estimate(
                        obs[idx], act[idx], self.actor, self.old_actor, base_noise=b_noise
                    )
                ratio = est["ratio"]  # [b]
                log_ratio = est["log_ratio"]  # [b]
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip).float().mean().item())
                stats["clip_fraction"].append(clip_frac)
                stats["approx_kl"].append(approx_kl)
                stats["cfm_loss_new"].append(float(est["cfm_loss_new"].mean().item()))
                stats["cfm_loss_old"].append(float(est["cfm_loss_old"].mean().item()))
                stats["ratio_mean"].append(float(ratio.mean().item()))
                stats["ratio_std"].append(float(ratio.std(unbiased=False).item()))
                stats["log_ratio_std"].append(float(log_ratio.std(unbiased=False).item()))

                if effective_train_actor:
                    kl_bad = not np.isfinite(approx_kl) or (
                        cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl
                    )
                    if kl_bad:
                        stop_epochs = True
                        break
                    self._actor_step(ratio, advantage[idx])

        self.last_approx_kl = float(np.mean(stats["approx_kl"])) if stats["approx_kl"] else 0.0
        self.last_diagnostics = {
            key: (float(np.mean(vals)) if vals else 0.0)
            for key, vals in stats.items()
            if key not in ("critic_loss", "clip_fraction")
        }
        mean_critic = float(np.mean(stats["critic_loss"])) if stats["critic_loss"] else 0.0
        mean_clip = float(np.mean(stats["clip_fraction"])) if stats["clip_fraction"] else 0.0
        return mean_critic, mean_clip

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor | None, ...]:
        """Concatenate episode tensors and compute normalized GAE advantages."""
        device = next(self.actor.parameters()).device
        critic_device = next(self.critic.parameters()).device
        advantages, returns, old_vals = [], [], []
        for episode in episodes:
            with torch.no_grad():
                stacked = np.vstack([episode.obs, episode.last_obs[None]])  # [T+1, O]
                stacked_t = torch.from_numpy(stacked).to(device=critic_device, dtype=torch.float32)  # [T+1, O]
                values = self.critic(stacked_t).cpu().numpy()  # [T+1]
            adv, target = self.advantages.estimate(episode.reward, values, episode.terminated)
            advantages.append(adv)
            returns.append(target)
            old_vals.append(values[:-1].astype(np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)

        advantage = join(advantages)  # [N]
        raw_rewards = np.concatenate([e.reward for e in episodes])
        ep_totals = np.array([float(np.sum(e.reward)) for e in episodes], dtype=np.float64)
        no_step_signal = float(np.std(raw_rewards)) < 1e-4 and float(np.max(np.abs(raw_rewards))) < 1e-3
        no_episode_signal = float(np.ptp(ep_totals)) < 1e-5 and float(np.max(np.abs(ep_totals))) < 1e-3
        if no_step_signal or no_episode_signal:
            advantage = torch.zeros_like(advantage)  # [N]
        else:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)  # [N]

        has_noise = all("base_noise" in e.extras for e in episodes)
        base_noise = join([e.extras["base_noise"] for e in episodes]) if has_noise else None  # [N, A]
        return (
            join([e.obs for e in episodes]),
            join([e.act for e in episodes]),
            advantage,
            join(returns),
            join(old_vals),
            base_noise,
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize trainer weights, optimizers, and diagnostics for checkpointing."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "last_approx_kl": self.last_approx_kl,
            "last_diagnostics": dict(self.last_diagnostics),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore trainer weights, optimizers, and diagnostics from a checkpoint dict."""
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.last_approx_kl = float(state.get("last_approx_kl", 0.0))
        self.last_diagnostics = dict(state.get("last_diagnostics", self.last_diagnostics))
        self.old_actor = copy.deepcopy(self.actor).eval().requires_grad_(False)


if "fpo" not in ALGORITHMS:
    ALGORITHMS.add("fpo", FPOTrainer)
