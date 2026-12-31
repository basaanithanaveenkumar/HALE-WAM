"""ReinFlow Clipped PPO trainer for stochastic flow-matching policies."""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from loguru import logger

from Halo_VLA.rl.algorithms.advantage_estimator import AdvantageEstimator
from Halo_VLA.rl.algorithms.reinflow.reinflow_config import ReinFlowConfig
from Halo_VLA.rl.algorithms.reinflow.reinflow_policy import ReinFlowPolicy
from Halo_VLA.rl.policy.critic import Critic
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.rollout.rollout_pool import RolloutPool


class ReinFlowTrainer:
    """Alternates ReinFlow chain rollouts and Clipped PPO updates on saved denoising chains."""

    def __init__(
        self,
        policy: ReinFlowPolicy,
        critic: Critic,
        pool: RolloutPool | None,
        config: ReinFlowConfig,
    ) -> None:
        self.policy = policy
        self.critic = critic
        self.pool = pool
        self.config = config
        self.advantages = AdvantageEstimator(config.gamma, config.gae_lambda)
        self.actor_optimizer = torch.optim.Adam(self.policy.base_actor.parameters(), lr=config.lr)
        self.noise_optimizer = torch.optim.Adam(self.policy.noise_net.parameters(), lr=config.noise_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.last_approx_kl: float = 0.0
        self.last_metrics: dict[str, float] = {}

    def train(self) -> None:
        """Run ``config.iterations`` collect-update iterations."""
        if self.pool is None:
            raise ValueError("RolloutPool must be provided to call ReinFlowTrainer.train()")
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
                "reinflow iter {:3d} | success {:5.1%} | critic {:.4f} | clipfrac {:.2f} | kl {:.4f} | sigma {:.3f} | {}{:.0f}s",
                iteration,
                float(np.mean([e.success for e in episodes])),
                critic_loss,
                clip_fraction,
                self.last_approx_kl,
                self.last_metrics.get("mean_sigma", 0.0),
                "(policy frozen, critic warm-up) " if warmup else "",
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(self.state_dict(), cfg.checkpoint)

    def update(self, episodes: list[Episode], train_actor: bool = True) -> tuple[float, float]:
        """Run PPO epochs over saved ReinFlow chains; return ``(mean_critic_loss, mean_clip_frac)``."""
        if not episodes:
            raise ValueError("Cannot update ReinFlowTrainer with an empty list of episodes")
        cfg = self.config
        obs, chains, old_log_prob, advantage, returns, old_values = self._batch(episodes)
        effective_train = train_actor
        if effective_train and float(advantage.abs().max().item()) < 1e-7:
            logger.warning(
                "ReinFlow batch has zero reward variance; skipping policy update to preserve pretrained flow"
            )
            effective_train = False

        stats: dict[str, list[float]] = {
            "critic_loss": [],
            "policy_loss": [],
            "clip_fraction": [],
            "approx_kl": [],
            "entropy": [],
            "mean_sigma": [],
        }
        stop_epochs = False

        for _ in range(cfg.epochs):
            if stop_epochs:
                break
            perm = torch.randperm(len(obs), device=obs.device)
            for idx in perm.split(cfg.batch_size):
                c_loss = self._step_critic(obs[idx], returns[idx], old_values[idx])
                stats["critic_loss"].append(c_loss)
                should_stop = self._step_policy(
                    obs[idx],
                    chains[idx],
                    old_log_prob[idx],
                    advantage[idx],
                    effective_train,
                    stats,
                )
                if should_stop:
                    stop_epochs = True
                    break

        self.last_approx_kl = float(np.mean(stats["approx_kl"])) if stats["approx_kl"] else 0.0
        mean_critic = float(np.mean(stats["critic_loss"])) if stats["critic_loss"] else 0.0
        mean_clip = float(np.mean(stats["clip_fraction"])) if stats["clip_fraction"] else 0.0
        self.last_metrics = {
            "critic_loss": mean_critic,
            "policy_loss": float(np.mean(stats["policy_loss"])) if stats["policy_loss"] else 0.0,
            "clip_fraction": mean_clip,
            "approx_kl": self.last_approx_kl,
            "entropy": float(np.mean(stats["entropy"])) if stats["entropy"] else 0.0,
            "mean_sigma": float(np.mean(stats["mean_sigma"])) if stats["mean_sigma"] else 0.0,
        }
        return mean_critic, mean_clip

    def _step_critic(
        self,
        obs_b: torch.Tensor,
        returns_b: torch.Tensor,
        old_values_b: torch.Tensor,
    ) -> float:
        """One clipped value-loss gradient step on ``self.critic``."""
        cfg = self.config
        v_pred = self.critic(obs_b)  # [b]
        if cfg.clip_vloss:
            v_clipped = old_values_b + torch.clamp(v_pred - old_values_b, -cfg.clip, cfg.clip)  # [b]
            loss_c = cfg.vf_coef * torch.max(
                (v_pred - returns_b).pow(2),
                (v_clipped - returns_b).pow(2),
            ).mean()
        else:
            loss_c = cfg.vf_coef * (v_pred - returns_b).pow(2).mean()
        self.critic_optimizer.zero_grad()
        loss_c.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        return float(loss_c.item())

    def _step_policy(
        self,
        obs_b: torch.Tensor,
        chains_b: torch.Tensor,
        old_lp_b: torch.Tensor,
        adv_b: torch.Tensor,
        train_actor: bool,
        stats: dict[str, list[float]],
    ) -> bool:
        """One ReinFlow PPO minibatch step. Returns ``True`` when KL early stopping triggers."""
        cfg = self.config
        use_bf16 = obs_b.device.type == "cuda" and torch.cuda.is_bf16_supported()
        if not train_actor:
            ctx = torch.no_grad()
        elif use_bf16:
            ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            ctx = nullcontext()

        with ctx:
            new_lp, entropy, mean_sigma = self.policy.evaluate_chain(obs_b, chains_b)
        log_ratio = new_lp - old_lp_b  # [b]
        ratio = log_ratio.exp()  # [b]
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
        clip_frac = float(((ratio - 1.0).abs() > cfg.clip).float().mean().item())
        stats["clip_fraction"].append(clip_frac)
        stats["entropy"].append(float(entropy.mean().item()))
        stats["mean_sigma"].append(float(mean_sigma.item()))

        if not train_actor:
            stats["approx_kl"].append(approx_kl)
            stats["policy_loss"].append(0.0)
            return False

        if cfg.target_kl is not None and (not np.isfinite(approx_kl) or approx_kl > 1.5 * cfg.target_kl):
            stats["approx_kl"].append(approx_kl)
            stats["policy_loss"].append(0.0)
            return True

        prev_policy = self._clone_state_dict(self.policy.state_dict())
        prev_actor_opt = self._clone_opt_state(self.actor_optimizer)
        prev_noise_opt = self._clone_opt_state(self.noise_optimizer)

        clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)  # [b]
        pg_loss = -torch.min(ratio * adv_b, clipped * adv_b).mean()  # scalar
        loss_a = pg_loss - cfg.ent_coef * entropy.mean()  # scalar
        self.actor_optimizer.zero_grad()
        self.noise_optimizer.zero_grad()
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.base_actor.parameters(), cfg.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.policy.noise_net.parameters(), cfg.max_grad_norm)
        self.actor_optimizer.step()
        self.noise_optimizer.step()
        stats["policy_loss"].append(float(pg_loss.item()))

        with torch.no_grad():
            post_lp, _, _ = self.policy.evaluate_chain(obs_b, chains_b)
            post_lr = post_lp - old_lp_b  # [b]
            post_kl = float(((post_lr.exp() - 1.0) - post_lr).mean().item())
        stats["approx_kl"].append(post_kl)
        if cfg.target_kl is not None and (not np.isfinite(post_kl) or post_kl > 4.0 * cfg.target_kl):
            self.policy.load_state_dict(prev_policy)
            self.actor_optimizer.load_state_dict(prev_actor_opt)
            self.noise_optimizer.load_state_dict(prev_noise_opt)
            logger.warning(
                "ReinFlow post-step KL {:.4f} exceeded 4x target_kl {:.4f}; rolled back step",
                post_kl,
                cfg.target_kl,
            )
            return True
        return False

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Flatten episodes into ``(obs, chains, old_log_prob, advantage, returns, old_values)``."""
        device = next(self.policy.parameters()).device
        critic_device = next(self.critic.parameters()).device
        advantages: list[np.ndarray] = []
        returns: list[np.ndarray] = []
        old_vals: list[np.ndarray] = []
        chain_parts: list[np.ndarray] = []

        for episode in episodes:
            if "chain" not in episode.extras:
                raise ValueError(
                    "ReinFlowTrainer requires episode.extras['chain'] of shape [T, K+1, A]"
                )
            chain_arr = np.asarray(episode.extras["chain"], dtype=np.float32)
            expected_shape = (len(episode.obs), self.policy.num_steps + 1, self.policy.act_dim)
            if chain_arr.shape != expected_shape:
                raise ValueError(
                    f"Expected episode.extras['chain'] shape {expected_shape}, got {chain_arr.shape}"
                )
            chain_parts.append(chain_arr)
            with torch.no_grad():
                stacked = np.vstack([episode.obs, episode.last_obs[None]])  # [T+1, O]
                value = self.critic(torch.from_numpy(stacked).to(critic_device)).cpu().numpy()  # [T+1]
            adv, target = self.advantages.estimate(episode.reward, value, episode.terminated)
            advantages.append(adv)
            returns.append(target)
            old_vals.append(value[:-1].astype(np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts, axis=0), dtype=torch.float32, device=device)

        advantage = join(advantages)
        raw_rewards = np.concatenate([e.reward for e in episodes])
        ep_totals = np.array([float(np.sum(e.reward)) for e in episodes], dtype=np.float64)
        no_step = float(np.std(raw_rewards)) < 1e-4 and float(np.max(np.abs(raw_rewards))) < 1e-3
        no_ep = float(np.ptp(ep_totals)) < 1e-5 and float(np.max(np.abs(ep_totals))) < 1e-3
        if no_step or no_ep:
            advantage = torch.zeros_like(advantage)
        else:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        return (
            join([e.obs for e in episodes]),
            join(chain_parts),
            join([e.log_prob for e in episodes]),
            advantage,
            join(returns),
            join(old_vals),
        )

    @staticmethod
    def _clone_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Deep-clone tensor entries of a module state dict for KL rollback."""
        return {k: v.detach().clone() for k, v in state.items()}

    @staticmethod
    def _clone_opt_state(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        """Deep-clone an optimizer state dict so Adam moments roll back cleanly."""
        raw = optimizer.state_dict()
        return {
            "state": {
                pid: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                for pid, st in raw["state"].items()
            },
            "param_groups": [dict(g) for g in raw["param_groups"]],
        }

    def state_dict(self) -> dict[str, Any]:
        """Return full checkpoint dictionary covering policy, critic, and all optimizers."""
        return {
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "noise_optimizer": self.noise_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "last_approx_kl": self.last_approx_kl,
            "last_metrics": dict(self.last_metrics),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore policy, critic, optimizer states, and diagnostic fields."""
        self.policy.load_state_dict(state["policy"])
        self.critic.load_state_dict(state["critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.noise_optimizer.load_state_dict(state["noise_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.last_approx_kl = float(state.get("last_approx_kl", 0.0))
        self.last_metrics = dict(state.get("last_metrics", {}))


ALGORITHMS.register_module(name="reinflow")(ReinFlowTrainer)
