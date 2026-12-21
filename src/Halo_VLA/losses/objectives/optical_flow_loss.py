"""Loss on predicted dense 2-D optical flow channels (L1 endpoint + edge-aware smoothness)."""

from __future__ import annotations

import torch
import torch.nn as nn


class OpticalFlowLoss(nn.Module):
    """Masked L1 + spatial smoothness loss for predicted 2-D optical flow ``[N, 2, H, W]``.

    Args:
        flow_weight: weight of the L1 endpoint error term.
        smoothness_weight: weight of the spatial flow gradient smoothness regularizer.
    """

    def __init__(self, flow_weight: float = 1.0, smoothness_weight: float = 0.1) -> None:
        super().__init__()
        self.flow_weight = flow_weight
        self.smoothness_weight = smoothness_weight

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / mask.sum().clamp(min=1.0)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute optical-flow endpoint error and first-order spatial smoothness loss.

        Args:
            pred: ``[N, 2, H, W]`` predicted ``(dx, dy)`` normalized flow.
            target: ``[N, 2, H, W]`` ground-truth optical flow.
            valid: ``[N, 1, H, W]`` validity mask.
        """
        pred, target = pred.float(), target.float()
        err = self._masked_mean((pred - target).abs(), valid)
        dx = (pred[..., :, 1:] - pred[..., :, :-1]).abs()
        dy = (pred[..., 1:, :] - pred[..., :-1, :]).abs()
        vx = valid[..., :, 1:] * valid[..., :, :-1]
        vy = valid[..., 1:, :] * valid[..., :-1, :]
        smooth = self._masked_mean(dx, vx) + self._masked_mean(dy, vy)
        total = self.flow_weight * err + self.smoothness_weight * smooth
        return {
            "loss_optical_flow": total,
            "loss_optical_flow_l1": err,
            "loss_optical_flow_smooth": smooth,
        }
