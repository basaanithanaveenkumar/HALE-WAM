"""The toy data: blobs on a circle, so a wrong sample is easy to see."""

from __future__ import annotations

import math

import torch


class RingOfBlobs:
    """``blobs`` Gaussians evenly spaced on a circle.

    Args:
        blobs: number of Gaussians.
        radius: circle radius.
        spread: standard deviation of each blob.
    """

    def __init__(self, blobs: int = 8, radius: float = 2.2, spread: float = 0.12) -> None:
        angles = torch.arange(blobs) * (2 * math.pi / blobs)
        self.centres = radius * torch.stack([angles.cos(), angles.sin()], dim=1)  # [blobs, 2]
        self.spread = spread

    def sample(self, count: int) -> torch.Tensor:
        """``count`` data points ``[count, 2]``."""
        chosen = self.centres[torch.randint(len(self.centres), (count,))]  # [count, 2]
        return chosen + self.spread * torch.randn(count, 2)

    def on_target(self, points: torch.Tensor) -> float:
        """Share of ``points [N, 2]`` within three standard deviations of some blob."""
        nearest = torch.cdist(points, self.centres).min(dim=1).values  # [N]
        return float((nearest < 3 * self.spread).float().mean())
