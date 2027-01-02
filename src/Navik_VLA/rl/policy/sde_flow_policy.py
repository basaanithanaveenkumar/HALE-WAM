"""RL policy adapter wrapping Navik-VLM's flow-matching decoder with stochastic SDE sampling."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.nn.blocks.heads.sde_flow_sampler import SDEFlowSampler


class SDEFlowPolicy(nn.Module):
    """Wraps a flow-matching action decoder to expose SDE rollouts, trajectory probabilities,
    and Clipped PPO / GRPO surrogate losses over tractable Gaussian step log-densities.

    Args:
        flow_decoder: module with signature ``(x_t [B, A], t [B], cond [B, O]) -> velocity [B, A]``.
        action_chunk_size: number of timesteps per predicted chunk.
        action_dim: action dimensionality per timestep.
        num_steps: SDE integration steps.
        sigma: diffusion noise scale injected at each step.
        schedule: noise schedule (``"constant"``, ``"cosine"``, or ``"linear_decay"``).
    """

    def __init__(
        self,
        flow_decoder: nn.Module,
        action_chunk_size: int = 16,
        action_dim: int = 14,
        num_steps: int = 24,
        sigma: float = 0.15,
        schedule: str = "cosine",
    ) -> None:
        super().__init__()
        self.flow_decoder = flow_decoder
        self.action_chunk_size = int(action_chunk_size)
        self.action_dim = int(action_dim)
        self.sampler = SDEFlowSampler(num_steps=num_steps, sigma=sigma, schedule=schedule)

    @property
    def flat_dim(self) -> int:
        """Flattened action chunk width ``action_chunk_size * action_dim``."""
        return self.action_chunk_size * self.action_dim

    @torch.no_grad()
    def sample_trajectories(self, cond: torch.Tensor, n_trajectories: int = 4) -> dict[str, torch.Tensor]:
        """Sample ``n_trajectories`` candidate action chunks and their probabilities for ``cond [B, O]``."""
        out = self.sampler.sample(self.flow_decoder, cond, self.flat_dim, n_trajectories=n_trajectories)
        B = cond.size(0)
        return {
            "actions": out["samples"].view(B, n_trajectories, self.action_chunk_size, self.action_dim),
            "log_probs": out["log_probs"],
            "probs": out["probs"],
            "entropy": out["entropy"],
            "chain": out["chain"],
        }

    def evaluate_chain(self, cond: torch.Tensor, chain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-evaluate ``(log_probs [B, N], entropy [B, N])`` cleanly for gradient updates."""
        return self.sampler.evaluate_log_prob(self.flow_decoder, cond, chain)

    def ppo_loss(
        self,
        cond: torch.Tensor,
        chain: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        *,
        clip_eps: float = 0.2,
        ent_coef: float = 0.005,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Clipped PPO objective directly over flow-matching SDE trajectory log-probabilities."""
        new_log_probs, entropy = self.evaluate_chain(cond, chain)
        log_ratio = new_log_probs - old_log_probs.detach()
        ratio = torch.exp(log_ratio)
        adv = advantages.detach()
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        policy_loss = -torch.min(unclipped, clipped).mean()
        total = policy_loss - ent_coef * entropy.mean()
        approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach())
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().detach())
        return total, {
            "policy_loss": float(policy_loss.detach()),
            "approx_kl": approx_kl,
            "clip_fraction": clip_frac,
            "entropy": float(entropy.mean().detach()),
        }
