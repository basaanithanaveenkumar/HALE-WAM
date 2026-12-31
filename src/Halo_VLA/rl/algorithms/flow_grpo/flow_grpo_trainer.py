"""Flow-GRPO trainer: critic-free group-relative RL with exact analytical SDE ref-KL."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from loguru import logger
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_policy import FlowGRPOPolicy
from Halo_VLA.rl.algorithms.flow_grpo.marginal_sde_sampler import MarginalSDESampler
from Halo_VLA.rl.registry import ALGORITHMS
from Halo_VLA.rl.rollout.episode import Episode


class FlowGRPOTrainer:
    """Optimizes a flow-matching actor using group-normalized returns and analytical ref-KL."""

    def __init__(
        self,
        actor: nn.Module,
        pool,
        config: FlowGRPOConfig,
        sampler: MarginalSDESampler | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        if isinstance(actor, FlowGRPOPolicy):
            self.policy = actor
            self.actor = actor.actor
            self.sampler = sampler if sampler is not None else actor.sampler
        else:
            self.sampler = sampler if sampler is not None else MarginalSDESampler(config)
            self.actor = actor
            self.policy = FlowGRPOPolicy(actor, config, self.sampler)

        self.ref_actor = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), config.lr)
        self.last_approx_kl: float = 0.0
        self.last_ref_kl: float = 0.0
        self.last_clip_fraction: float = 0.0
        self.last_mean_step_std: float = 0.0
        self.last_mean_chain_norm: float = 0.0

    def train(self) -> None:
        """Run ``config.iterations`` Flow-GRPO rollout and policy-update iterations."""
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
            episodes = self.pool.collect(
                self.policy,
                env_seeds,
                explore=True,
                noise_seeds=noise_seeds,
            )
            ref_kl, clip_frac = self.update(episodes)
            logger.info(
                "FlowGRPO iter {:3d} | train success {:5.1%} | ref_kl {:.4f} | clipfrac {:.2f} | std {:.4f} | {:.0f}s",
                iteration,
                np.mean([e.success for e in episodes]),
                ref_kl,
                clip_frac,
                self.last_mean_step_std,
                time.time() - started,
            )
            if (iteration + 1) % cfg.save_every == 0 or iteration == cfg.iterations - 1:
                torch.save(self.state_dict(), cfg.checkpoint)

    def update(self, episodes: list[Episode]) -> tuple[float, float]:
        """Group-normalize returns and perform clipped Flow-GRPO updates over saved chains."""
        cfg = self.config
        obs, chains, old_log_prob, advantage = self._batch(episodes)
        self.last_mean_chain_norm = float(chains.norm(dim=-1).mean().item())
        if float(advantage.abs().max().item()) < 1e-8:
            logger.debug("FlowGRPO skipping update: zero group return variance")
            self._reset_last_metrics(keep_chain_norm=True)
            return 0.0, 0.0

        clip_fractions: list[float] = []
        ref_kls: list[float] = []
        kls: list[float] = []
        step_stds: list[float] = []
        stop_epochs = False

        for _ in range(cfg.epochs):
            if stop_epochs:
                break
            perm = torch.randperm(len(obs), device=obs.device)
            for batch in perm.split(cfg.batch_size):
                new_lp, ref_kl_vec, mean_std = self.sampler.evaluate_chain(
                    self.actor,
                    obs[batch],
                    chains[batch],
                    ref_actor=self.ref_actor,
                )  # [B], [B], float
                log_ratio = new_lp - old_log_prob[batch]  # [B]
                ratio = log_ratio.exp()  # [B]
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip).float().mean().item())
                clip_fractions.append(clip_frac)
                kls.append(approx_kl)
                step_stds.append(mean_std)

                if cfg.target_kl is not None and approx_kl > 1.5 * cfg.target_kl:
                    stop_epochs = True
                    break

                clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)  # [B]
                adv_b = advantage[batch]  # [B]
                pg_loss = -torch.min(ratio * adv_b, clipped * adv_b).mean()
                kl_ref = ref_kl_vec.mean() if ref_kl_vec is not None else torch.zeros_like(pg_loss)
                loss = pg_loss + cfg.kl_coef * kl_ref

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                ref_kls.append(float(kl_ref.item()))

        self.last_approx_kl = float(np.mean(kls)) if kls else 0.0
        self.last_ref_kl = float(np.mean(ref_kls)) if ref_kls else 0.0
        self.last_clip_fraction = float(np.mean(clip_fractions)) if clip_fractions else 0.0
        self.last_mean_step_std = float(np.mean(step_stds)) if step_stds else 0.0
        return self.last_ref_kl, self.last_clip_fraction

    def _reset_last_metrics(self, keep_chain_norm: bool = False) -> None:
        self.last_approx_kl = 0.0
        self.last_ref_kl = 0.0
        self.last_clip_fraction = 0.0
        self.last_mean_step_std = 0.0
        if not keep_chain_norm:
            self.last_mean_chain_norm = 0.0

    def _batch(self, episodes: list[Episode]) -> tuple[torch.Tensor, ...]:
        """Validate episodes and broadcast group-relative advantages across timesteps."""
        if not episodes:
            raise ValueError("FlowGRPOTrainer.update requires at least one episode")
        g_size = self.config.group_size
        if len(episodes) % g_size != 0:
            raise ValueError(
                f"Episode count ({len(episodes)}) must be divisible by group_size ({g_size})"
            )
        for idx, ep in enumerate(episodes):
            if "chain" not in ep.extras:
                raise ValueError(
                    f"Episode {idx} is missing extras['chain']; collect with FlowGRPOPolicy"
                )

        device = next(self.actor.parameters()).device
        ep_returns = np.array([float(ep.reward.sum()) for ep in episodes], dtype=np.float32)
        advantages: list[np.ndarray] = []
        for start in range(0, len(episodes), g_size):
            group_r = ep_returns[start : start + g_size]
            mean_r = float(group_r.mean())
            std_r = float(group_r.std())
            for ep, ret in zip(episodes[start : start + g_size], group_r):
                norm_adv = 0.0 if std_r < 1e-8 else (float(ret) - mean_r) / (std_r + 1e-8)
                advantages.append(np.full(len(ep.reward), norm_adv, dtype=np.float32))

        def join(parts: list[np.ndarray]) -> torch.Tensor:
            return torch.as_tensor(np.concatenate(parts), dtype=torch.float32, device=device)

        return (
            join([e.obs for e in episodes]),
            join([e.extras["chain"] for e in episodes]),
            join([e.log_prob for e in episodes]),
            join(advantages),
        )

    def state_dict(self) -> dict[str, object]:
        """Serialize actor, frozen reference actor, optimizer, and last diagnostics."""
        return {
            "actor": self.actor.state_dict(),
            "ref_actor": self.ref_actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "last_approx_kl": self.last_approx_kl,
            "last_ref_kl": self.last_ref_kl,
            "last_clip_fraction": self.last_clip_fraction,
            "last_mean_step_std": self.last_mean_step_std,
            "last_mean_chain_norm": self.last_mean_chain_norm,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore actor, frozen reference actor, optimizer, and last diagnostics."""
        self.actor.load_state_dict(state["actor"])  # type: ignore[arg-type]
        self.ref_actor.load_state_dict(state["ref_actor"])  # type: ignore[arg-type]
        self.optimizer.load_state_dict(state["optimizer"])  # type: ignore[arg-type]
        self.last_approx_kl = float(state.get("last_approx_kl", 0.0))
        self.last_ref_kl = float(state.get("last_ref_kl", 0.0))
        self.last_clip_fraction = float(state.get("last_clip_fraction", 0.0))
        self.last_mean_step_std = float(state.get("last_mean_step_std", 0.0))
        self.last_mean_chain_norm = float(state.get("last_mean_chain_norm", 0.0))


if "flow_grpo" not in ALGORITHMS:
    ALGORITHMS.add("flow_grpo", FlowGRPOTrainer)
