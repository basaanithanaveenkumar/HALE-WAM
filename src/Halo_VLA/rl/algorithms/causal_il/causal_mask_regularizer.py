"""Causal graph mask regularizer and history dropout for imitation learning."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from Halo_VLA.rl.algorithms.causal_il.causal_il_config import CausalILConfig


class CausalMaskRegularizer(nn.Module):
    """Conditions policy inputs on binary causal masks and applies history dropout.

    During training, masks ``m in {0, 1}^D`` zero out occluded observation features and
    are concatenated as an explicit indicator so the policy learns to rely on whichever
    feature subset is causally predictive rather than latching onto spurious cues.
    """

    def __init__(self, config: CausalILConfig) -> None:
        super().__init__()
        self.config = config

    def sample_masks(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample binary masks ``[B, D]`` keeping at least one feature active per row."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        obs_dim = self.config.obs_dim
        keep_prob = 1.0 - self.config.mask_prob
        probs = torch.full((batch_size, obs_dim), keep_prob, device=device, dtype=dtype)  # [B, D]
        mask = torch.bernoulli(probs, generator=generator)  # [B, D]
        all_zero = mask.sum(dim=-1) == 0  # [B]
        if torch.any(all_zero):
            n_empty = int(all_zero.sum().item())
            fallback = torch.randint(0, obs_dim, (n_empty,), device=device, generator=generator)  # [E]
            mask[all_zero] = F.one_hot(fallback, num_classes=obs_dim).to(dtype=dtype)  # [E, D]
        return mask

    def apply_mask(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Zero masked features and concatenate the mask indicator ``[..., 2 * D]``."""
        obs_dim = self.config.obs_dim
        if obs.shape[-1] != obs_dim:
            raise ValueError(f"Expected obs last dim {obs_dim}, got {obs.shape[-1]}")
        if mask.shape[-1] != obs_dim:
            raise ValueError(f"Expected mask last dim {obs_dim}, got {mask.shape[-1]}")
        mask_b = mask.to(device=obs.device, dtype=obs.dtype)  # [..., D]
        if mask_b.dim() == 1 and obs.dim() > 1:
            mask_b = mask_b.expand_as(obs)  # [..., D]
        elif mask_b.shape != obs.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} is incompatible with obs shape {tuple(obs.shape)}"
            )
        masked_obs = obs * mask_b  # [..., D]
        return torch.cat([masked_obs, mask_b], dim=-1)  # [..., 2*D]

    def apply_history_dropout(
        self,
        obs: torch.Tensor,
        spurious_indices: Sequence[int] | None = None,
        prob: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Randomly zero spurious/past-action features during training to break copying."""
        indices = list(self.config.spurious_indices if spurious_indices is None else spurious_indices)
        drop_prob = self.config.history_dropout_prob if prob is None else prob
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError(f"history dropout prob must be in [0, 1], got {drop_prob}")
        if not indices or drop_prob == 0.0 or not self.training:
            return obs
        if obs.shape[-1] != self.config.obs_dim:
            raise ValueError(f"Expected obs last dim {self.config.obs_dim}, got {obs.shape[-1]}")
        out = obs.clone()  # [..., D]
        lead_shape = obs.shape[:-1]
        keep_prob = torch.full(lead_shape + (1,), 1.0 - drop_prob, device=obs.device, dtype=obs.dtype)
        keep_flag = torch.bernoulli(keep_prob, generator=generator)  # [..., 1]
        idx_t = torch.tensor(indices, device=obs.device, dtype=torch.long)  # [S]
        selected = out.index_select(dim=-1, index=idx_t)  # [..., S]
        dropped = selected * keep_flag  # [..., S]
        out[..., idx_t] = dropped  # [..., D]
        return out

    def forward(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor | None = None,
        apply_dropout: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Condition ``obs [B, D]`` on a causal mask, returning ``(conditioned [B, 2*D], mask [B, D])``."""
        if obs.dim() != 2:
            raise ValueError(f"Expected 2D obs [B, D], got shape {tuple(obs.shape)}")
        clean_obs = self.apply_history_dropout(obs) if apply_dropout else obs  # [B, D]
        if mask is None:
            if self.training:
                mask = self.sample_masks(obs.shape[0], device=obs.device, dtype=obs.dtype)  # [B, D]
            else:
                mask = torch.ones_like(obs)  # [B, D]
        conditioned = self.apply_mask(clean_obs, mask)  # [B, 2*D]
        return conditioned, mask

    def masked_bc_loss(
        self,
        policy: nn.Module,
        obs: torch.Tensor,
        expert_actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute masked behavior cloning loss plus causal consistency regularization."""
        if obs.dim() != 2:
            raise ValueError(f"Expected 2D obs [B, D], got shape {tuple(obs.shape)}")
        if obs.shape[0] != expert_actions.shape[0]:
            raise ValueError(
                f"Batch size mismatch: obs has {obs.shape[0]}, expert_actions has {expert_actions.shape[0]}"
            )
        cond_main, mask_main = self.forward(obs, mask=mask, apply_dropout=True)  # [B, 2*D], [B, D]
        pred_main = policy(cond_main)  # [B, A]
        bc_loss = F.mse_loss(pred_main, expert_actions)  # []

        if self.config.intervention_weight > 0.0:
            alt_mask = self.sample_masks(obs.shape[0], device=obs.device, dtype=obs.dtype)  # [B, D]
            # Keep active features disjoint only when possible; otherwise compare against alt mask.
            cond_alt = self.apply_mask(obs, alt_mask)  # [B, 2*D]
            pred_alt = policy(cond_alt)  # [B, A]
            consistency_loss = F.mse_loss(pred_main, pred_alt.detach())  # []
        else:
            consistency_loss = torch.zeros_like(bc_loss)  # []

        total = bc_loss + self.config.intervention_weight * consistency_loss  # []
        _ = mask_main
        return {
            "loss": total,
            "bc_loss": bc_loss,
            "consistency_loss": consistency_loss,
        }
