"""The action decoder: one latent back into a chunk of actions, coarse to fine."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.blocks.vita.temporal_residual_block import TemporalResidualBlock
from Navik_VLA.nn.blocks.vita.temporal_upsample_block import TemporalUpsampleBlock


class TemporalActionDecoder(nn.Module):
    """A few time steps are made from the latent and doubled until the chunk is full length.

    Mirrors the released ``temporal_upsample_v1`` decoder.

    Args:
        horizon: actions per chunk.
        action_dim: values per action.
        latent_dim: size of the latent.
        channels: width at the seed, then after each doubling.
        seed_length: time steps made directly from the latent.
        norm_groups: GroupNorm groups.

    Raises:
        NavikVLAConfigError: when the channels do not match ``horizon / seed_length`` doublings.
    """

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        latent_dim: int,
        channels: Sequence[int] = (256, 256, 192, 128, 64),
        seed_length: int = 2,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if seed_length * 2 ** (len(channels) - 1) != horizon:
            raise NavikVLAConfigError(
                f"seed_length {seed_length} doubled {len(channels) - 1} times does not give horizon {horizon}"
            )
        self.channels, self.seed_length, self.horizon = tuple(channels), seed_length, horizon
        self.input_projection = nn.Linear(latent_dim, channels[0] * seed_length)
        self.seed_refinement = TemporalResidualBlock(channels[0], norm_groups)
        self.upsample_blocks = nn.ModuleList(
            TemporalUpsampleBlock(before, after, norm_groups)
            for before, after in zip(channels, channels[1:])
        )
        self.output_norm = nn.GroupNorm(math.gcd(channels[-1], norm_groups), channels[-1])
        self.output_projection = nn.Conv1d(channels[-1], action_dim, kernel_size=1)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """``latent [B, Z]`` -> actions ``[B, H, A]``."""
        # 1. The latent becomes a short sequence.
        x = self.input_projection(latent).view(
            latent.shape[0], self.channels[0], self.seed_length
        )  # [B, C0, seed]
        x = self.seed_refinement(x)  # [B, C0, seed]
        # 2. Double the length until it matches the horizon.
        for block in self.upsample_blocks:
            x = block(x)  # [B, C_i, seed * 2^i]
        # 3. Read the action values at every step.
        x = self.output_projection(F.silu(self.output_norm(x)))  # [B, A, H]
        return x.transpose(1, 2)  # [B, H, A]
