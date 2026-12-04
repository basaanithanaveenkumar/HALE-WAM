"""The newest real frame of a padded batch."""

from __future__ import annotations

import torch


def last_observed_frame(images: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``images [B, T, 3, H, W]`` -> the last real frame of every sample, ``[B, 3, H, W]``.

    ``image_mask [B, T]`` is 1 for real frames, which come first; ``None`` means all are real.
    """
    if image_mask is None:
        return images[:, -1]
    index = (image_mask[:, : images.size(1)].sum(dim=1) - 1).clamp(min=0).long()  # [B]
    return images[torch.arange(images.size(0), device=images.device), index]
