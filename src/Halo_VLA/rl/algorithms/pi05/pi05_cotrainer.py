"""Heterogeneous co-trainer and reward-weighted RL fine-tuner for pi0.5."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.rl.algorithms.pi05.pi05_config import Pi05Config
from Halo_VLA.rl.algorithms.pi05.pi05_subtask_flow_policy import Pi05SubtaskFlowPolicy


class Pi05CoTrainer:
    """Co-trains pi0.5 on semantic-only web batches and robot action batches.

    Combines discrete subtask cross-entropy with conditional flow-matching MSE,
    plus an advantage-weighted flow-matching update for RL fine-tuning.
    """

    def __init__(
        self,
        policy: Pi05SubtaskFlowPolicy,
        lr: float = 1e-3,
        max_grad_norm: float = 1.0,
        config: Pi05Config | None = None,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
        self.policy = policy
        self.config = config if config is not None else policy.config
        self.max_grad_norm = float(max_grad_norm)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr)
        logger.debug("Initialized Pi05CoTrainer with lr={}", lr)

    def _compute_cfm_loss(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        subtask_ids: torch.Tensor | None,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (optionally weighted) conditional flow-matching MSE loss."""
        bsz = obs.size(0)
        x_0 = torch.randn_like(actions)  # [B, A]
        t = torch.rand((bsz,), device=obs.device, dtype=actions.dtype)  # [B]
        x_t = (1.0 - t[:, None]) * x_0 + t[:, None] * actions  # [B, A]
        target_v = actions - x_0  # [B, A]
        pred_v = self.policy.velocity(x_t, t, obs, subtask_ids=subtask_ids)  # [B, A]
        per_sample = (pred_v - target_v).pow(2).mean(dim=-1)  # [B]
        if weights is None:
            return per_sample.mean()  # []
        norm_w = weights / weights.sum().clamp_min(1e-8)  # [B]
        return (per_sample * norm_w).sum()  # []

    def compute_losses(
        self,
        obs: torch.Tensor,
        subtask_ids: torch.Tensor,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute subtask cross-entropy and masked flow-matching losses."""
        logits = self.policy.predict_subtask(obs)  # [B, V]
        subtask_loss = F.cross_entropy(logits, subtask_ids)  # []
        flow_loss = torch.zeros((), device=obs.device, dtype=obs.dtype)  # []
        if actions is not None:
            if actions.shape != (obs.size(0), self.policy.act_dim):
                raise ValueError(
                    f"actions must have shape [{obs.size(0)}, {self.policy.act_dim}], "
                    f"got {tuple(actions.shape)}"
                )
            mask = (
                torch.ones(obs.size(0), device=obs.device, dtype=torch.bool)
                if action_mask is None
                else action_mask.to(device=obs.device, dtype=torch.bool)
            )  # [B]
            if mask.shape != (obs.size(0),):
                raise ValueError(f"action_mask must have shape [{obs.size(0)}], got {tuple(mask.shape)}")
            if mask.any():
                flow_loss = self._compute_cfm_loss(
                    obs[mask],
                    actions[mask],
                    subtask_ids[mask],
                )
        total = (
            self.config.subtask_loss_weight * subtask_loss
            + self.config.flow_loss_weight * flow_loss
        )
        return {"total_loss": total, "subtask_loss": subtask_loss, "flow_loss": flow_loss}

    def step(
        self,
        obs: torch.Tensor,
        subtask_ids: torch.Tensor,
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Execute one heterogeneous co-training optimization step."""
        self.optimizer.zero_grad(set_to_none=True)
        losses = self.compute_losses(obs, subtask_ids, actions=actions, action_mask=action_mask)
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {name: float(val.detach().item()) for name, val in losses.items()}

    def rl_step(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        advantages: torch.Tensor,
        subtask_ids: torch.Tensor | None = None,
        beta: float = 1.0,
        max_weight: float = 20.0,
    ) -> dict[str, float]:
        """Execute one reward-weighted flow-matching RL fine-tuning step."""
        if advantages.ndim != 1 or advantages.size(0) != obs.size(0):
            raise ValueError(
                f"advantages must have shape [{obs.size(0)}], got {tuple(advantages.shape)}"
            )
        weights = torch.exp((advantages.detach() * beta).clamp(max=10.0)).clamp(max=max_weight)  # [B]
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._compute_cfm_loss(obs, actions, subtask_ids, weights=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return {
            "rl_flow_loss": float(loss.detach().item()),
            "weight_mean": float(weights.mean().item()),
        }
