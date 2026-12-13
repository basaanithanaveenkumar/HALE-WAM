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


def last_frame_per_camera(images: torch.Tensor, num_cameras: int) -> torch.Tensor:
    """``images [B, C * n, 3, H, W]`` stacked camera-major -> the newest frame of each camera,
    ``[B, C, 3, H, W]``. All cameras have the same ``n`` frames, so there is no padding to skip."""
    batch, total = images.shape[:2]
    return images.view(batch, num_cameras, total // num_cameras, *images.shape[2:])[:, :, -1]

