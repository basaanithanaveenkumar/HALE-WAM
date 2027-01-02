"""Helpers shared by the ``action`` package."""

from __future__ import annotations

import torch
from torch import Tensor


def _apply_mask(t: Tensor, mask: Tensor | None) -> Tensor:
    """Flatten a [B, T, D] tensor, applying a [B, T] boolean mask if given."""
    if mask is None:
        return t.reshape(-1, t.shape[-1])
    # mask: True where the timestep is valid
    return t[mask.to(device=t.device, dtype=torch.bool)]  # [N_valid, D]
