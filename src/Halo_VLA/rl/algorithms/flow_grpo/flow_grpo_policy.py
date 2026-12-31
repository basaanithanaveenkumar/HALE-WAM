"""Policy wrapper pairing a flow-matching actor with Flow-GRPO SDE sampling."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.algorithms.flow_grpo.marginal_sde_sampler import MarginalSDESampler


class FlowGRPOPolicy(nn.Module):
    """Wraps a flow actor exposing ``velocity(x_t, t, obs)`` for SDE RL rollouts.

    During exploration (``explore=True``), samples via ``MarginalSDESampler`` for
    ``config.train_steps`` (denoising reduction) and returns the full denoising chain.
    During evaluation (``explore=False``), integrates the deterministic ODE for
    ``config.eval_steps``.
    """

    def __init__(
        self,
        actor: nn.Module,
        config: FlowGRPOConfig,
        sampler: MarginalSDESampler | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(actor, "velocity"):
            raise ValueError("actor must expose a velocity(x_t, t, obs) method")
        self.actor = actor
        self.config = config
        self.sampler = sampler if sampler is not None else MarginalSDESampler(config)
        self.act_dim = int(actor.act_dim)
        self.obs_dim = int(actor.obs_dim)
        self.num_steps = int(config.eval_steps)

    def velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs: torch.Tensor,
    ) -> torch.Tensor:
        """Delegate velocity field evaluation to the underlying flow actor."""
        return self.actor.velocity(x_t, t, obs)  # [B, A]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Run deterministic ODE inference for ``obs [..., O]`` -> ``[..., A]``."""
        leading = obs.shape[:-1]
        flat_obs = obs.reshape(-1, obs.shape[-1])  # [N, O]
        actions = self.sampler.sample_ode(self.actor, flat_obs)  # [N, A]
        return actions.view(*leading, self.act_dim)  # [..., A]

    def sample_with_extras(
        self,
        obs: torch.Tensor,
        explore: bool = True,
        generators: list[torch.Generator] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Sample actions with exact SDE log-prob and denoising chain metadata."""
        bsz = obs.size(0)
        if not explore:
            actions = self.sampler.sample_ode(self.actor, obs, num_steps=self.config.eval_steps)  # [B, A]
            zeros_lp = torch.zeros(bsz, device=obs.device, dtype=torch.float32)  # [B]
            return actions, zeros_lp, {}
        actions, log_prob, chain = self.sampler.sample(
            self.actor,
            obs,
            num_steps=self.config.train_steps,
            generators=generators,
        )  # [B, A], [B], [B, K+1, A]
        return actions, log_prob, {"chain": chain}

    def evaluate_chain(
        self,
        obs: torch.Tensor,
        chain: torch.Tensor,
        ref_actor: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """Re-evaluate saved SDE chains under the current policy and optional reference."""
        return self.sampler.evaluate_chain(self.actor, obs, chain, ref_actor=ref_actor)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        """Return a narrow fallback Normal around the deterministic ODE action."""
        mean = self(obs)  # [..., A]
        std = torch.full_like(mean, self.config.min_std)  # [..., A]
        return torch.distributions.Normal(mean, std)
