"""Reinforce Adjoint Matching (RAM) trainer for flow-matching policies."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch import nn

from Halo_VLA.rl.algorithms.ram.ram_config import RAMConfig
from Halo_VLA.rl.algorithms.ram.ram_policy import RAMPolicy
from Halo_VLA.rl.algorithms.ram.ram_target_builder import RAMTargetBuilder
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode


class RAMTrainer:
    """Optimizes a flow-matching actor via pure supervised regression on RAM targets.

    Replaces SDE denoising rollouts and backward adjoint sweeps with analytic
    re-noising and a control-variate reward-corrected velocity target.
    """

    def __init__(
        self,
        actor: nn.Module,
        pool: Any,
        config: RAMConfig,
    ) -> None:
        self.actor = actor
        self.ref_actor = copy.deepcopy(actor).eval().requires_grad_(False)
        self.pool = pool
        self.config = config
        self.policy = RAMPolicy(
            actor=actor,
            num_flow_steps=config.num_flow_steps,
            init_noise_std=config.init_noise_std,
        )
        self.target_builder = RAMTargetBuilder(
            kl_beta=config.kl_beta,
            target_mode=config.target_mode,
            t_min=config.t_min,
            t_max=config.t_max,
            num_time_samples=config.num_time_samples,
        )
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.last_loss: float = 0.0
        self.last_ref_mse: float = 0.0
        self.last_metrics: dict[str, float] = {}

    def train(self) -> None:
        """Run ``config.iterations`` collect-and-regress RAM iterations."""
        cfg = self.config
        if self.pool is None:
            raise ValueError("RAMTrainer.train requires a non-None rollout pool.")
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
            episodes = self.pool.collect(
                self.policy, env_seeds, explore=True, noise_seeds=noise_seeds
            )
            metrics = self.update(episodes)
            metric_str = " | ".join(
                f"{key} {metrics[key]:.4f}"
                for key in cfg.console_metrics
                if key in metrics
            )
            logger.info(
                "RAM iter {:3d} | train success {:5.1%} | {} | {:.0f}s",
                iteration,
                float(np.mean([e.success for e in episodes])),
                metric_str,
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(self.state_dict(), cfg.checkpoint)

    def _compute_batch(
        self,
        episodes: list[Episode],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flatten episodes and compute clipped group-relative return advantages."""
        device = next(self.actor.parameters()).device
        g_size = self.config.group_size
        clip_val = self.config.advantage_clip
        ep_returns = np.array(
            [float(ep.reward.sum()) for ep in episodes], dtype=np.float32
        )
        advantages: list[np.ndarray] = []
        for start in range(0, len(episodes), g_size):
            group_r = ep_returns[start : start + g_size]
            mean_r = float(group_r.mean())
            std_r = float(group_r.std()) + 1e-8
            for ep, ret in zip(episodes[start : start + g_size], group_r):
                norm_adv = float(np.clip((ret - mean_r) / std_r, -clip_val, clip_val))
                advantages.append(np.full(len(ep.reward), norm_adv, dtype=np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)

        obs = join([ep.obs for ep in episodes])              # [T_total, O]
        act = join([ep.act for ep in episodes])              # [T_total, A]
        adv = join(advantages)                               # [T_total]
        return obs, act, adv

    def _step_minibatch(
        self,
        obs_b: torch.Tensor,
        act_b: torch.Tensor,
        adv_b: torch.Tensor,
    ) -> dict[str, float]:
        """Execute one supervised flow-regression gradient step."""
        obs_rep, x_t, t, v_target, v_ref = self.target_builder.build(
            ref_actor=self.ref_actor,
            obs=obs_b,
            x_1=act_b,
            advantage=adv_b,
        )
        v_pred = self.actor.velocity(x_t, t, obs_rep)        # [N, A]
        diff_target = v_pred - v_target                      # [N, A]
        loss = (diff_target * diff_target).mean()            # scalar
        diff_ref = v_pred.detach() - v_ref                   # [N, A]
        ref_mse = (diff_ref * diff_ref).mean()               # scalar
        target_norm = v_target.norm(dim=-1).mean()           # scalar

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()
        return {
            "loss": float(loss.item()),
            "ref_mse": float(ref_mse.item()),
            "target_norm": float(target_norm.item()),
            "grad_norm": float(grad_norm.item()),
        }

    def update(self, episodes: list[Episode]) -> dict[str, float]:
        """Group-normalize episode returns and regress velocity onto RAM targets."""
        if not episodes:
            raise ValueError("RAMTrainer.update requires at least one episode.")
        cfg = self.config
        obs, act, advantage = self._compute_batch(episodes)
        adv_std = float(advantage.std(unbiased=False).item())
        records: list[dict[str, float]] = []

        for _ in range(cfg.epochs):
            perm = torch.randperm(obs.size(0), device=obs.device)
            for idx in perm.split(cfg.batch_size):
                step_metrics = self._step_minibatch(obs[idx], act[idx], advantage[idx])
                records.append(step_metrics)

        metrics = {
            key: float(np.mean([row[key] for row in records]))
            for key in ("loss", "ref_mse", "target_norm", "grad_norm")
        }
        metrics["advantage_std"] = adv_std
        self.last_loss = metrics["loss"]
        self.last_ref_mse = metrics["ref_mse"]
        self.last_metrics = metrics
        return metrics

    def state_dict(self) -> dict[str, Any]:
        """Serialize trainer weights, reference actor, optimizer, and metrics."""
        return {
            "actor": self.actor.state_dict(),
            "ref_actor": self.ref_actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_dim": int(self.actor.obs_dim),
            "act_dim": int(self.actor.act_dim),
            "last_metrics": dict(self.last_metrics),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore trainer weights, reference actor, optimizer, and metrics."""
        self.actor.load_state_dict(state["actor"])
        self.ref_actor.load_state_dict(state["ref_actor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.last_metrics = dict(state.get("last_metrics", {}))
        self.last_loss = float(self.last_metrics.get("loss", 0.0))
        self.last_ref_mse = float(self.last_metrics.get("ref_mse", 0.0))


if "ram" not in ALGORITHMS:
    ALGORITHMS.add("ram", RAMTrainer)
