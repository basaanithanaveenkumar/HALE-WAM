"""π_RL trainer: Clipped PPO + GAE over a two-layer VLA denoising MDP."""

from __future__ import annotations

import copy
import time
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
from loguru import logger

from Halo_VLA.rl.algorithms.advantage_estimator import AdvantageEstimator
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.algorithms.pi_rl.pi_rl_policy import PiRLPolicy
from Halo_VLA.rl.policy.critic import Critic
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.rollout.rollout_pool import RolloutPool


class PiRLTrainer:
    """Alternates π_RL chain rollouts and Clipped PPO updates with optional ref-actor KL."""

    def __init__(
        self,
        policy: PiRLPolicy,
        critic: Critic,
        pool: RolloutPool | None,
        config: PiRLConfig,
    ) -> None:
        self.policy = policy
        self.critic = critic
        self.pool = pool
        self.config = config
        self.advantages = AdvantageEstimator(config.gamma, config.gae_lambda)
        self.actor_optimizer = torch.optim.Adam(policy.base_actor.parameters(), lr=config.lr)
        self.noise_optimizer = (
            torch.optim.Adam(policy.noise_net.parameters(), lr=config.noise_lr)
            if policy.noise_net is not None
            else None
        )
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)
        self.ref_actor = (
            copy.deepcopy(policy.base_actor).eval().requires_grad_(False)
            if config.kl_coef > 0.0
            else None
        )
        self.last_approx_kl: float = 0.0
        self.last_metrics: dict[str, float] = {}

    def train(self) -> None:
        """Run ``config.iterations`` collect-update iterations."""
        if self.pool is None:
            raise ValueError("RolloutPool must be provided to call PiRLTrainer.train()")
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
                "pi_rl[{}] iter {:3d} | success {:5.1%} | critic {:.4f} | clipfrac {:.2f} | kl {:.4f} | {:.0f}s",
                cfg.mode,
                iteration,
                float(np.mean([e.success for e in episodes])),
                critic_loss,
                clip_fraction,
                self.last_approx_kl,
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(self.state_dict(), cfg.checkpoint)

    def update(self, episodes: list[Episode], train_actor: bool = True) -> tuple[float, float]:
        """Run PPO epochs over saved π_RL chains -> ``(mean_critic_loss, mean_clip_frac)``."""
        if not episodes:
            raise ValueError("Cannot update PiRLTrainer with an empty list of episodes")
        cfg = self.config
        obs, chains, old_lp, adv, returns, old_vals = self._batch(episodes)
        effective = train_actor
        if effective and float(adv.abs().max().item()) < 1e-7:
            logger.warning("π_RL batch has zero reward variance; skipping policy update")
            effective = False

        stats: dict[str, list[float]] = {
            k: [] for k in ("critic_loss", "policy_loss", "clip_fraction", "approx_kl", "ref_kl", "entropy", "mean_sigma")
        }
        stop = False
        for _ in range(cfg.epochs):
            if stop:
                break
            for idx in torch.randperm(len(obs), device=obs.device).split(cfg.batch_size):
                stats["critic_loss"].append(self._step_critic(obs[idx], returns[idx], old_vals[idx]))
                if self._step_policy(obs[idx], chains[idx], old_lp[idx], adv[idx], effective, stats):
                    stop = True
                    break

        self.last_approx_kl = float(np.mean(stats["approx_kl"])) if stats["approx_kl"] else 0.0
        self.last_metrics = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
        return self.last_metrics["critic_loss"], self.last_metrics["clip_fraction"]

    def _step_critic(self, obs_b: torch.Tensor, ret_b: torch.Tensor, old_v: torch.Tensor) -> float:
        """One clipped value-loss gradient step on ``self.critic``."""
        cfg = self.config
        v_pred = self.critic(obs_b)  # [b]
        if cfg.clip_vloss:
            v_clip = old_v + torch.clamp(v_pred - old_v, -cfg.clip, cfg.clip)  # [b]
            loss_c = cfg.vf_coef * torch.max((v_pred - ret_b).pow(2), (v_clip - ret_b).pow(2)).mean()
        else:
            loss_c = cfg.vf_coef * (v_pred - ret_b).pow(2).mean()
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
        """One π_RL PPO minibatch step. Returns ``True`` when KL early stopping triggers."""
        cfg = self.config
        ctx = torch.no_grad() if not train_actor else nullcontext()
        with ctx:
            new_lp, entropy, mean_sigma = self.policy.evaluate_chain(obs_b, chains_b)
        log_ratio = new_lp - old_lp_b  # [b]
        ratio = log_ratio.exp()  # [b]
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
        stats["clip_fraction"].append(float(((ratio - 1.0).abs() > cfg.clip).float().mean().item()))
        stats["entropy"].append(float(entropy.mean().item()))
        stats["mean_sigma"].append(float(mean_sigma.item()))

        if not train_actor or (
            cfg.target_kl is not None and (not np.isfinite(approx_kl) or approx_kl > 1.5 * cfg.target_kl)
        ):
            stats["approx_kl"].append(approx_kl)
            stats["policy_loss"].append(0.0)
            stats["ref_kl"].append(0.0)
            return bool(train_actor)

        snap = self._snapshot()
        clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)  # [b]
        pg_loss = -torch.min(ratio * adv_b, clipped * adv_b).mean()  # scalar
        kl_pen = (
            self.policy.ref_kl(obs_b, chains_b, self.ref_actor).mean()
            if self.ref_actor is not None
            else torch.zeros_like(pg_loss)
        )
        loss_a = pg_loss + cfg.kl_coef * kl_pen - cfg.ent_coef * entropy.mean()
        self.actor_optimizer.zero_grad()
        if self.noise_optimizer is not None:
            self.noise_optimizer.zero_grad()
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.base_actor.parameters(), cfg.max_grad_norm)
        if self.policy.noise_net is not None and self.noise_optimizer is not None:
            torch.nn.utils.clip_grad_norm_(self.policy.noise_net.parameters(), cfg.max_grad_norm)
            self.noise_optimizer.step()
        self.actor_optimizer.step()
        stats["policy_loss"].append(float(pg_loss.item()))
        stats["ref_kl"].append(float(kl_pen.item()))

        with torch.no_grad():
            post_lr = self.policy.evaluate_chain(obs_b, chains_b)[0] - old_lp_b  # [b]
            post_kl = float(((post_lr.exp() - 1.0) - post_lr).mean().item())
        stats["approx_kl"].append(post_kl)
        if cfg.target_kl is not None and (not np.isfinite(post_kl) or post_kl > 4.0 * cfg.target_kl):
            self._restore(snap)
            logger.warning("π_RL post-step KL {:.4f} > 4x target_kl; rolled back step", post_kl)
            return True
        return False

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Flatten episodes into ``(obs, chains, old_lp, adv, returns, old_vals)``."""
        device = next(self.policy.parameters()).device
        c_dev = next(self.critic.parameters()).device
        advs, rets, vals, chains = [], [], [], []
        for ep in episodes:
            if "chain" not in ep.extras:
                raise ValueError("PiRLTrainer requires episode.extras['chain'] of shape [T, K+1, A]")
            c_arr = np.asarray(ep.extras["chain"], dtype=np.float32)
            expected = (len(ep.obs), self.policy.num_steps + 1, self.policy.act_dim)
            if c_arr.shape != expected:
                raise ValueError(f"Expected chain shape {expected}, got {c_arr.shape}")
            chains.append(c_arr)
            with torch.no_grad():
                stacked = np.vstack([ep.obs, ep.last_obs[None]])  # [T+1, O]
                v = self.critic(torch.from_numpy(stacked).to(c_dev)).cpu().numpy()  # [T+1]
            a, target = self.advantages.estimate(ep.reward, v, ep.terminated)
            advs.append(a)
            rets.append(target)
            vals.append(v[:-1].astype(np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts, axis=0), dtype=torch.float32, device=device)

        advantage = join(advs)
        raw_r = np.concatenate([e.reward for e in episodes])
        ep_tot = np.array([float(np.sum(e.reward)) for e in episodes], dtype=np.float64)
        flat = (float(np.std(raw_r)) < 1e-4 and float(np.max(np.abs(raw_r))) < 1e-3) or (
            float(np.ptp(ep_tot)) < 1e-5 and float(np.max(np.abs(ep_tot))) < 1e-3
        )
        advantage = torch.zeros_like(advantage) if flat else (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        return join([e.obs for e in episodes]), join(chains), join([e.log_prob for e in episodes]), advantage, join(rets), join(vals)

    @staticmethod
    def _clone_opt(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        """Deep-clone an optimizer state dict for KL rollback."""
        raw = optimizer.state_dict()
        return {
            "state": {
                pid: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                for pid, st in raw["state"].items()
            },
            "param_groups": [dict(g) for g in raw["param_groups"]],
        }

    def _snapshot(self) -> dict[str, Any]:
        """Clone policy and optimizer states for KL rollback."""
        return {
            "policy": {k: v.detach().clone() for k, v in self.policy.state_dict().items()},
            "actor_opt": self._clone_opt(self.actor_optimizer),
            "noise_opt": self._clone_opt(self.noise_optimizer) if self.noise_optimizer is not None else None,
        }

    def _restore(self, snap: dict[str, Any]) -> None:
        """Restore policy and optimizer states after a destructive KL step."""
        self.policy.load_state_dict(snap["policy"])
        self.actor_optimizer.load_state_dict(snap["actor_opt"])
        if self.noise_optimizer is not None and snap["noise_opt"] is not None:
            self.noise_optimizer.load_state_dict(snap["noise_opt"])

    def state_dict(self) -> dict[str, Any]:
        """Serialize policy, critic, optional ref actor, optimizers, and diagnostics."""
        return {
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "ref_actor": self.ref_actor.state_dict() if self.ref_actor is not None else None,
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "noise_optimizer": self.noise_optimizer.state_dict() if self.noise_optimizer is not None else None,
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "last_approx_kl": self.last_approx_kl,
            "last_metrics": dict(self.last_metrics),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore policy, critic, optional ref actor, optimizers, and diagnostics."""
        self.policy.load_state_dict(state["policy"])
        self.critic.load_state_dict(state["critic"])
        if self.ref_actor is not None and state.get("ref_actor") is not None:
            self.ref_actor.load_state_dict(state["ref_actor"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        if self.noise_optimizer is not None and state.get("noise_optimizer") is not None:
            self.noise_optimizer.load_state_dict(state["noise_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.last_approx_kl = float(state.get("last_approx_kl", 0.0))
        self.last_metrics = dict(state.get("last_metrics", {}))


if "pi_rl" not in ALGORITHMS:
    ALGORITHMS.add("pi_rl", PiRLTrainer)
