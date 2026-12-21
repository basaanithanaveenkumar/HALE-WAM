"""VLM spatial feature prior head for Gaussian-perturbed bridge flow matching."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class LatentSpatialPrior(nn.Module):
    """Maps VLM spatial context tokens ``[B, K, D]`` to a smooth spatial prior ``[B, C, H, W]``.

    Used as the mean ``mu_prior`` in Gaussian-perturbed bridge flow matching
    (``x_0 = mu_prior + sigma * eps``) so both training and sampling shorten transport distance
    without collapsing multi-modal futures into deterministic regression. The output convolution is
    zero-initialized so training begins from the standard isotropic Gaussian prior.
    """

    def __init__(
        self,
        context_dim: int,
        out_channels: int,
        *,
        hidden_channels: int = 64,
        max_scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.max_scale = float(max_scale)
        self.proj = nn.Conv2d(self.context_dim, self.hidden_channels, kernel_size=1)
        self.act = nn.SiLU()
        self.out_conv = nn.Conv2d(self.hidden_channels, self.out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    @staticmethod
    def _tokens_to_grid(tokens: torch.Tensor) -> torch.Tensor:
        """Reshape or pool ``[B, K, D]`` spatial tokens into a 2-D grid ``[B, D, S, S]``."""
        bsz, count, dim = tokens.shape
        side = max(1, int(math.isqrt(count)))
        if side * side == count:
            return tokens.transpose(1, 2).reshape(bsz, dim, side, side)  # [B, D, S, S]
        # Take the most recent square block of tokens if multiple frames/cameras are concatenated.
        sq = side * side
        if count > sq:
            return tokens[:, -sq:, :].transpose(1, 2).reshape(bsz, dim, side, side)  # [B, D, S, S]
        grid_1d = tokens.transpose(1, 2).unsqueeze(-1)  # [B, D, K, 1]
        return F.adaptive_avg_pool2d(grid_1d, (1, 1))  # [B, D, 1, 1]

    def forward(self, context_tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """``context_tokens [B, K, D]`` -> spatial prior mean ``[B, out_channels, H, W]``."""
        if context_tokens.dim() == 2:
            context_tokens = context_tokens.unsqueeze(1)  # [B, 1, D]
        grid = self._tokens_to_grid(context_tokens)  # [B, D, S, S]
        feat = self.act(self.proj(grid))  # [B, H_c, S, S]
        upsampled = F.interpolate(feat, size=(height, width), mode="bilinear", align_corners=False)  # [B, H_c, H, W]
        raw = self.out_conv(upsampled)  # [B, out_C, H, W]
        return self.max_scale * torch.tanh(raw)  # [B, out_C, H, W]
