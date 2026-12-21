"""Temporal Gradient Matching (TGM) loss for temporally consistent depth prediction."""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalGradientMatchingLoss(nn.Module):
    """Penalizes mismatch in frame-to-frame depth changes (Video Depth Anything, CVPR 2025).

    Static background pixels have zero temporal difference, so this loss concentrates gradient
    signal on moving arms and manipulated objects.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked L1 on consecutive frame differences.

        Args:
            pred: ``[B, F, C, H, W]`` predicted sequence (e.g. encoded depth or depth residual).
            target: ``[B, F, C, H, W]`` ground-truth sequence.
            valid: optional ``[B, F, 1, H, W]`` validity mask.

        Returns:
            Scalar masked L1 temporal-gradient loss (0 when ``F < 2``).
        """
        if pred.size(1) < 2:
            return pred.new_zeros(())
        pred_f = pred.float()  # [B, F, C, H, W]
        target_f = target.float()  # [B, F, C, H, W]
        dp = pred_f[:, 1:] - pred_f[:, :-1]  # [B, F-1, C, H, W]
        dt = target_f[:, 1:] - target_f[:, :-1]  # [B, F-1, C, H, W]
        diff = (dp - dt).abs()  # [B, F-1, C, H, W]
        if valid is None:
            return diff.mean()
        pair_valid = valid[:, 1:].float() * valid[:, :-1].float()  # [B, F-1, 1, H, W]
        denom = (pair_valid.sum() * pred.size(2)).clamp(min=1.0)
        return (diff * pair_valid).sum() / denom
