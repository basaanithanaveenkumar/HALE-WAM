"""The action transformer: which way to move from the current latent, given only the time."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.nn.blocks.vita.velocity_block import VelocityBlock


class VelocityNetwork(nn.Module):
    """``u(z, timestep)``. It sees no image, text or robot state: those are already inside ``z0``.

    Args:
        latent_dim: size of the flow latent.
        width: transformer width.
        num_layers: blocks.
        num_heads, head_dim: attention shape.
        ffn_dim: feed-forward hidden width.
        frequency_dim: size of the sinusoidal time embedding (even).
    """

    def __init__(
        self,
        latent_dim: int,
        width: int = 1024,
        num_layers: int = 30,
        num_heads: int = 24,
        head_dim: int = 128,
        ffn_dim: int = 4096,
        frequency_dim: int = 256,
    ) -> None:
        super().__init__()
        self.width, self.frequency_dim = width, frequency_dim
        self.input_projection = nn.Linear(latent_dim, width)
        self.time_embedding = nn.Sequential(
            nn.Linear(frequency_dim, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.blocks = nn.ModuleList(
            VelocityBlock(width, num_heads, head_dim, ffn_dim) for _ in range(num_layers)
        )
        self.head = nn.Linear(width, latent_dim)

    def sinusoid(self, timestep: torch.Tensor) -> torch.Tensor:
        """``timestep [B]`` -> cosine and sine features ``[B, frequency_dim]``."""
        half = self.frequency_dim // 2
        wide = timestep.to(torch.float32)
        exponent = torch.arange(half, device=timestep.device, dtype=torch.float32) / half
        angles = torch.outer(wide, torch.pow(10000.0, -exponent))  # [B, F/2]
        return torch.cat([angles.cos(), angles.sin()], dim=1).to(timestep.dtype)  # [B, F]

    def forward(self, latent: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """``latent [B, Z]``, ``timestep [B]`` in ``[0, 1000]`` -> velocity ``[B, Z]``."""
        # 1. The time conditions every block.
        embedded = self.time_embedding(self.sinusoid(timestep))  # [B, D]
        modulation = self.time_projection(embedded).view(-1, 6, self.width)  # [B, 6, D]
        # 2. The latent is a sequence of one token.
        x = self.input_projection(latent).unsqueeze(1)  # [B, 1, D]
        for block in self.blocks:
            x = block(x, modulation)  # [B, 1, D]
        # 3. Back to the latent's size.
        return self.head(x[:, 0])  # [B, Z]
