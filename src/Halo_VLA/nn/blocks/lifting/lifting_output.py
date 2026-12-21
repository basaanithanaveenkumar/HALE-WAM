"""Structured output dataclass emitted by :class:`SpatialLifter`."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LiftingOutput:
    """Result of :class:`SpatialLifter`: flattened tokens, 2D BEV map, optional tri-planes, and TB metrics."""

    tokens: torch.Tensor
    bev_map: torch.Tensor
    metrics: dict[str, torch.Tensor]
    planes: dict[str, torch.Tensor] | None = None
    plane_tokens: dict[str, torch.Tensor] | None = None
