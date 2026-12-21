"""Stands in for the VAE and the video transformer of VITA-WAM."""

from __future__ import annotations

import torch
from torch import nn


class ToyVisionEncoder(nn.Module):
    """A small CNN that returns one key and one value per image patch, informed of the robot state.

    The released model takes these from the last layer of a pretrained video transformer, whose
    context holds the instruction and a linear projection of the robot state. The state matters
    here: the Q-Former normalises it (``LayerNorm``), which removes its mean and scale, so this
    pass is the one that keeps the exact values. Two coordinate maps are added to the image
    because a plain CNN with attention on top finds positions poorly without them.

    Args:
        state_dim: robot state size.
        width: width of the keys and values.
    """

    def __init__(self, state_dim: int, width: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(5, 64, 5, 2, 2),  # 3 colours + x, y maps
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(128, width, 3, 2, 1),
        )
        self.state_projection = nn.Linear(state_dim, width)
        self.to_key = nn.Linear(width, width)
        self.to_value = nn.Linear(width, width)

    def forward(
        self, image: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``image [B, 3, H, W]``, ``state [B, S]`` -> ``keys, values [B, P, D]``."""
        batch, _, height, width = image.shape
        # 1. Where every pixel is.
        ys = torch.linspace(-1, 1, height, device=image.device)  # [H]
        xs = torch.linspace(-1, 1, width, device=image.device)  # [W]
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W] each
        coordinates = torch.stack([grid_x, grid_y]).expand(batch, -1, -1, -1)  # [B, 2, H, W]
        # 2. Patch features, as a sequence.
        features = self.cnn(torch.cat([image, coordinates], dim=1))  # [B, D, h, w]
        tokens = features.flatten(2).transpose(1, 2)  # [B, P, D]
        # 3. Every patch also learns where the robot is.
        tokens = tokens + self.state_projection(state).unsqueeze(1)  # [B, P, D]
        # 4. Keys say what is where, values carry the detail.
        return self.to_key(tokens), self.to_value(tokens)  # [B, P, D] each
