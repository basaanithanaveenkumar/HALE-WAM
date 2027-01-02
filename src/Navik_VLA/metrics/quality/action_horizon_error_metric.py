"""Cumulative horizon L1 and RMSE action error metrics (e.g. 0-1s, 0-2s, 0-3s)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from Navik_VLA.core.base_metric import RoboticsMetricBase


class ActionHorizonErrorMetric(RoboticsMetricBase):
    """Tracks masked L1 (MAE) and RMSE action error over cumulative future horizons."""

    name = "next_action_prediction_error"

    def __init__(
        self,
        action_dim: int,
        prediction_horizon_seconds: float = 3.0,
        horizons_seconds: tuple[float, ...] = (1.0, 2.0, 3.0),
    ) -> None:
        if action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {action_dim}")
        if prediction_horizon_seconds <= 0.0:
            raise ValueError(f"prediction_horizon_seconds must be > 0, got {prediction_horizon_seconds}")
        if not horizons_seconds or any(horizon <= 0.0 for horizon in horizons_seconds):
            raise ValueError("horizons_seconds must be a non-empty tuple of positive floats")
        self.action_dim = int(action_dim)
        self.prediction_horizon_seconds = float(prediction_horizon_seconds)
        self.horizons_seconds = tuple(float(horizon) for horizon in horizons_seconds)
        self.reset()

    @staticmethod
    def _horizon_label(horizon_seconds: float) -> str:
        """Format ``1.0 -> '0_1s'`` or ``1.5 -> '0_1.5s'``."""
        if abs(horizon_seconds - round(horizon_seconds)) < 1e-6:
            return f"0_{int(round(horizon_seconds))}s"
        return f"0_{horizon_seconds:g}s"

    def steps_for_horizon(self, chunk_steps: int, horizon_seconds: float) -> int:
        """Map a physical horizon in seconds onto the leading number of chunk steps."""
        if chunk_steps < 1:
            raise ValueError(f"chunk_steps must be >= 1, got {chunk_steps}")
        scaled = int(round(chunk_steps * float(horizon_seconds) / self.prediction_horizon_seconds))
        return max(1, min(int(chunk_steps), scaled))

    def reset(self) -> None:
        """Clear accumulated error sums and valid element counts."""
        self._l1_sum: dict[float, float] = dict.fromkeys(self.horizons_seconds, 0.0)
        self._sq_sum: dict[float, float] = dict.fromkeys(self.horizons_seconds, 0.0)
        self._count: dict[float, float] = dict.fromkeys(self.horizons_seconds, 0.0)

    def _build_weight_mask(
        self,
        pred: Tensor,
        mask: Tensor | None,
        action_dim_mask: Tensor | None,
    ) -> Tensor:
        """Combine timestep ``mask [B, T]`` and ``action_dim_mask [B, D] | [D]`` into ``[B, T, D]``."""
        weights = torch.ones_like(pred, dtype=torch.float64)
        if mask is not None:
            if mask.shape != pred.shape[:2]:
                raise ValueError(f"mask shape {tuple(mask.shape)} != expected {tuple(pred.shape[:2])}")
            weights = weights * mask.detach().cpu().to(dtype=torch.float64).unsqueeze(-1)
        if action_dim_mask is not None:
            dim_mask = action_dim_mask.detach().cpu().to(dtype=torch.float64)
            if dim_mask.dim() == 1 and dim_mask.size(0) == pred.size(2):
                dim_mask = dim_mask.view(1, 1, -1)
            elif dim_mask.dim() == 2 and dim_mask.shape == (pred.size(0), pred.size(2)):
                dim_mask = dim_mask.unsqueeze(1)
            else:
                raise ValueError(
                    f"action_dim_mask shape {tuple(dim_mask.shape)} incompatible with pred {tuple(pred.shape)}"
                )
            weights = weights * dim_mask
        return weights

    def update(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        action_dim_mask: Tensor | None = None,
    ) -> None:
        """Accumulate masked L1 and squared error for each configured horizon."""
        if pred.dim() != 3 or target.dim() != 3:
            raise ValueError(f"Expected 3-D [B, T, D] tensors, got {tuple(pred.shape)} and {tuple(target.shape)}")
        if pred.shape != target.shape:
            raise ValueError(f"pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}")
        if pred.size(-1) != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {pred.size(-1)}")
        diff = (pred.detach().cpu().to(dtype=torch.float64) - target.detach().cpu().to(dtype=torch.float64))
        weights = self._build_weight_mask(diff, mask, action_dim_mask)
        abs_err = diff.abs() * weights
        sq_err = (diff * diff) * weights
        chunk_steps = diff.size(1)
        for horizon in self.horizons_seconds:
            end_step = self.steps_for_horizon(chunk_steps, horizon)
            self._l1_sum[horizon] += float(abs_err[:, :end_step].sum().item())
            self._sq_sum[horizon] += float(sq_err[:, :end_step].sum().item())
            self._count[horizon] += float(weights[:, :end_step].sum().item())

    def compute(self) -> dict[str, float]:
        """Return ``next_action_prediction_error_{l1,rmse}_<h>`` for every configured horizon."""
        result: dict[str, float] = {}
        for horizon in self.horizons_seconds:
            label = self._horizon_label(horizon)
            denom = max(self._count[horizon], 1.0)
            result[f"next_action_prediction_error_l1_{label}"] = self._l1_sum[horizon] / denom
            result[f"next_action_prediction_error_rmse_{label}"] = math.sqrt(self._sq_sum[horizon] / denom)
        return result
