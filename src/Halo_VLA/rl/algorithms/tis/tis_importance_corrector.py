"""Truncated Importance Sampling (TIS) corrector for train-inference mismatch."""

from __future__ import annotations

import torch

from Halo_VLA.rl.algorithms.tis.tis_config import TISConfig
from Halo_VLA.rl.registry import ALGORITHMS


class TISImportanceCorrector:
    """Corrects rollout-vs-trainer log-prob drift with TIS caps and sequence rejection.

    Registered under ``"tis"`` in :data:`Halo_VLA.rl.registry.ALGORITHMS`.
    """

    def __init__(self, config: TISConfig | None = None) -> None:
        self.config = config if config is not None else TISConfig()

    def _validate_inputs(
        self,
        log_prob_infer: torch.Tensor,
        log_prob_train: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate shapes/finiteness and broadcast advantages & mask to ``log_prob_train``."""
        if log_prob_infer.shape != log_prob_train.shape:
            raise ValueError(
                f"Shape mismatch: log_prob_infer {tuple(log_prob_infer.shape)} vs "
                f"log_prob_train {tuple(log_prob_train.shape)}"
            )
        if log_prob_train.dim() not in (1, 2):
            raise ValueError(
                f"Expected 1D [B] or 2D [B, T] log_probs, got shape {tuple(log_prob_train.shape)}"
            )
        if not torch.isfinite(log_prob_infer).all() or not torch.isfinite(log_prob_train).all():
            raise ValueError("log_prob_infer and log_prob_train must contain only finite values")

        if advantages.shape == log_prob_train.shape:
            adv = advantages
        elif log_prob_train.dim() == 2 and advantages.shape == (log_prob_train.shape[0],):
            adv = advantages.unsqueeze(-1).expand_as(log_prob_train)  # [B, T]
        else:
            raise ValueError(
                f"advantages shape {tuple(advantages.shape)} is incompatible with {tuple(log_prob_train.shape)}"
            )

        if mask is None:
            valid = torch.ones_like(log_prob_train, dtype=torch.float32)  # [B] or [B, T]
        else:
            if mask.shape != log_prob_train.shape:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} must match log_prob shape {tuple(log_prob_train.shape)}"
                )
            valid = mask.to(device=log_prob_train.device, dtype=torch.float32)  # [B] or [B, T]
        return adv, valid

    def _sequence_accept_mask(
        self,
        log_ratio: torch.Tensor,
        rho: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Reject sequences whose geometric-mean or max ratio exceeds ``seq_rejection_ratio``."""
        cap = self.config.seq_rejection_ratio
        if rho.dim() == 1:
            return (rho <= cap) & (rho >= (1.0 / cap))  # [B]

        denom = valid.sum(dim=-1).clamp_min(1.0)  # [B]
        geo_log_mean = (log_ratio * valid).sum(dim=-1) / denom  # [B]
        geo_ratio = torch.exp(geo_log_mean)  # [B]
        masked_rho = torch.where(valid > 0.0, rho, torch.ones_like(rho))  # [B, T]
        max_rho = masked_rho.max(dim=-1).values  # [B]
        seq_ok = (geo_ratio <= cap) & (geo_ratio >= (1.0 / cap)) & (max_rho <= cap)  # [B]
        return seq_ok.unsqueeze(-1).expand_as(rho)  # [B, T]

    def compute_loss(
        self,
        log_prob_infer: torch.Tensor,
        log_prob_train: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute stabilized TIS policy loss and exact mismatch diagnostics."""
        adv, valid = self._validate_inputs(log_prob_infer, log_prob_train, advantages, mask)
        raw_log_ratio = log_prob_train - log_prob_infer  # [B] or [B, T]
        log_ratio = raw_log_ratio.clamp(-self.config.max_log_ratio, self.config.max_log_ratio)
        rho = torch.exp(log_ratio)  # [B] or [B, T]

        if self.config.two_sided:
            w_tis = rho.clamp(min=self.config.lower_cap, max=self.config.truncation_cap)
            is_truncated = (rho > self.config.truncation_cap) | (rho < self.config.lower_cap)
        else:
            w_tis = rho.clamp(max=self.config.truncation_cap)
            is_truncated = rho > self.config.truncation_cap

        accept_mask = self._sequence_accept_mask(log_ratio, rho, valid)  # [B] or [B, T]
        accept_f = accept_mask.to(dtype=valid.dtype)
        effective_mask = valid * accept_f  # [B] or [B, T]
        valid_count = valid.sum().clamp_min(1.0)  # []
        eff_count = effective_mask.sum().clamp_min(1.0)  # []

        # Stop-gradient on importance weight so policy gradient scales by w_tis without biasing grad.
        per_token_loss = -(w_tis.detach() * log_prob_train * adv)  # [B] or [B, T]
        loss = (per_token_loss * effective_mask).sum() / eff_count  # []

        # k3 non-negative KL estimator: E[rho - 1 - log(rho)]
        k3_kl = ((rho - 1.0) - log_ratio)  # [B] or [B, T]
        mean_ratio = (rho * valid).sum() / valid_count  # []
        truncated_frac = (is_truncated.to(dtype=valid.dtype) * valid).sum() / valid_count  # []
        rejected_frac = ((1.0 - accept_f) * valid).sum() / valid_count  # []
        mismatch_kl = (k3_kl * valid).sum() / valid_count  # []

        return {
            "loss": loss,
            "mean_ratio": mean_ratio,
            "truncated_frac": truncated_frac,
            "rejected_frac": rejected_frac,
            "mismatch_kl": mismatch_kl,
        }


if "tis" not in ALGORITHMS:
    ALGORITHMS.add("tis", TISImportanceCorrector)
