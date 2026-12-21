"""Edge-focused losses at several scales, after Depth Pro's derivative losses."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional


class MultiScaleDerivativeLoss(nn.Module):
    """L1 between the spatial derivatives of prediction and target, at full size and at
    ``levels - 1`` halvings.

    A blurred edge has nearly the right average value but the wrong slope, so derivative losses
    punish blur that a plain L1 barely sees. The first derivative (gradient) matches slopes; the
    second (Laplacian) matches how sharply the slope turns, which is largest exactly at edges and
    creases. Coarser scales make wide edges matter too. Depth Pro (Bochkovskii et al., 2024)
    trains with first- and second-derivative losses over a scale pyramid for the same reason.

    Only pixel pairs (or triples) the teacher trusts count; downsampling averages trusted pixels
    only and keeps a coarse pixel when all of its four pixels are trusted.

    Args:
        levels: number of scales.
        laplacian: also match second derivatives.
    """

    def __init__(self, levels: int = 4, laplacian: bool = True) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be at least 1")
        self.levels, self.laplacian = levels, laplacian

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        """``pred``, ``target`` ``[N, C, H, W]`` and ``valid`` ``[N, 1, H, W]`` -> mean over scales."""
        total, used = pred.new_zeros(()), 0
        for level in range(self.levels):
            if level:
                if min(pred.shape[-2:]) < 4:
                    break
                pred, target, valid = (
                    self._halve(pred, valid),
                    self._halve(target, valid),
                    self._halve_mask(valid),
                )
            difference = pred - target  # derivatives are linear, so differentiate the difference
            total = total + self._first(difference, valid)
            if self.laplacian:
                total = total + self._second(difference, valid)
            used += 1
        return total / used

    @staticmethod
    def _mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values.abs() * mask).sum() / (mask.sum() * values.shape[1]).clamp(min=1.0)

    def _first(self, d: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = self._mean(d[..., :, 1:] - d[..., :, :-1], valid[..., :, 1:] * valid[..., :, :-1])
        y = self._mean(d[..., 1:, :] - d[..., :-1, :], valid[..., 1:, :] * valid[..., :-1, :])
        return x + y

    def _second(self, d: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        lap = (
            d[..., 1:-1, 2:]
            + d[..., 1:-1, :-2]
            + d[..., 2:, 1:-1]
            + d[..., :-2, 1:-1]
            - 4 * d[..., 1:-1, 1:-1]
        )
        mask = (
            valid[..., 1:-1, 2:]
            * valid[..., 1:-1, :-2]
            * valid[..., 2:, 1:-1]
            * valid[..., :-2, 1:-1]
            * valid[..., 1:-1, 1:-1]
        )
        return self._mean(lap, mask)

    @staticmethod
    def _halve(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return functional.avg_pool2d(values * valid, 2) / functional.avg_pool2d(valid, 2).clamp(
            min=1e-6
        )

    @staticmethod
    def _halve_mask(valid: torch.Tensor) -> torch.Tensor:
        return (functional.avg_pool2d(valid, 2) > 0.999).float()
