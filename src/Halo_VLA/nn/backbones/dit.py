"""Diffusion Transformer for image-like data (frames, depth, flow)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from Halo_VLA.nn.blocks import DiTBlock
from Halo_VLA.nn.positional import ScalarTimestepEmbedder


class DiT(nn.Module):
    """``noisy image -> patches -> adaLN blocks conditioned on time and context -> image``.

    Args:
        config: ``HaloVLMConfig`` (its ``dit_*`` fields and ``emb_dim``).
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden_size = config.dit_hidden_size
        patch_size = config.dit_patch_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_heads = config.dit_num_heads
        self.depth = config.dit_depth
        # A token must hold every value of its patch, or the network cannot carry the noise through
        # to cancel it and samples keep a grain that no number of steps removes.
        patch_values = patch_size * patch_size * config.dit_in_channels
        if patch_values > hidden_size:
            logger.warning(
                "DiT tokens are narrower than their patches ({} * {} * {} = {} > hidden_size {}): "
                "samples will keep residual noise; raise hidden_size or lower patch_size",
                patch_size, patch_size, config.dit_in_channels, patch_values, hidden_size,
            )
        self.patch_embed = nn.Conv2d(config.dit_in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        # Position table sized for the largest resolution; interpolated for smaller inputs.
        self.max_res = config.dit_max_resolution
        num_patches = (self.max_res // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=True)
        frequencies = getattr(config, "dit_time_freq_dim", 256)
        self.time_embed = ScalarTimestepEmbedder(hidden_size, frequency_embedding_size=frequencies)
        # MeanFlow predicts an average velocity, so the network also needs the interval length.
        self.interval_embed = ScalarTimestepEmbedder(hidden_size, frequency_embedding_size=frequencies)
        # The context gates the time embedding, so it modulates rather than only shifts it.
        self.context_embed = nn.Linear(config.emb_dim, hidden_size)
        self.context_gate = nn.Linear(config.emb_dim, hidden_size)
        dit_drop = float(getattr(config, "dit_dropout", 0.0))
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, self.num_heads, config.dit_mlp_ratio, dropout=dit_drop) for _ in range(self.depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.out_channels = config.dit_out_channels
        self.unpatch_embed = nn.Linear(hidden_size, patch_size * patch_size * self.out_channels)
        self.dino_dim = int(getattr(config, "dit_dino_dim", 0))
        self.dino_embed: nn.Linear | None = None
        self.dino_head: nn.Linear | None = None
        if self.dino_dim > 0:
            self.dino_embed = nn.Linear(self.dino_dim, hidden_size)
            self.dino_head = nn.Linear(hidden_size, self.dino_dim)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Xavier for linears; zeros for the adaLN outputs (adaLN-Zero), gate bias and output layer."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.context_gate.bias, 0)
        # The interval starts with no effect: u(z, r, t) begins as the plain velocity at r.
        nn.init.constant_(self.interval_embed.mlp[-1].weight, 0)
        nn.init.constant_(self.interval_embed.mlp[-1].bias, 0)
        nn.init.constant_(self.unpatch_embed.weight, 0)
        if self.dino_head is not None:
            nn.init.constant_(self.dino_head.weight, 0)

    def _positions(self, rows: int, cols: int) -> torch.Tensor:
        """The position table for a ``rows x cols`` patch grid, ``[1, rows*cols, D]``."""
        side = self.max_res // self.patch_size
        if rows == side and cols == side:
            return self.pos_embed
        grid = self.pos_embed.reshape(1, side, side, -1).permute(0, 3, 1, 2)  # [1, D, side, side]
        grid = F.interpolate(grid, size=(rows, cols), mode="bilinear", align_corners=False)  # [1, D, rows, cols]
        return grid.flatten(2).permute(0, 2, 1)  # [1, rows*cols, D]

    def _conditioning(
        self, t: torch.Tensor, interval: torch.Tensor | None, context: torch.Tensor | None
    ) -> torch.Tensor:
        """The per-sample conditioning vector ``[B, D]``."""
        interval = torch.zeros_like(t) if interval is None else interval  # [B]
        time = self.time_embed(t) + self.interval_embed(interval)  # [B, D]
        if context is None:
            return time
        gate = torch.sigmoid(self.context_gate(context))  # [B, D]
        return gate * time + self.context_embed(context)  # [B, D]

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor | None = None,
        interval: torch.Tensor | None = None,
        x_dino: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict a velocity.

        Args:
            x: noisy input ``[B, C, H, W]`` at time ``t``.
            t: timesteps ``[B]``: the start of the interval.
            context: conditioning ``[B, emb_dim]`` or ``None``.
            interval: interval lengths ``[B]``; ``None`` means 0, the instantaneous velocity.
            x_dino: optional noisy DINOv2 patch tokens ``[B, N, dino_dim]`` at time ``t``.

        Returns:
            ``[B, out_C, H, W]``, or ``(spatial [B, out_C, H, W], dino [B, N, dino_dim])``
            when ``x_dino`` is provided.
        """
        batch, _, height, width = x.shape
        p = self.patch_size
        # 1. Patchify and add positions (plus optional DINOv2 latent tokens).
        grid = self.patch_embed(x)  # [B, D, H/p, W/p]
        rows, cols = grid.shape[2], grid.shape[3]
        tokens = grid.flatten(2).transpose(1, 2)  # [B, N, D]
        if x_dino is not None and self.dino_embed is not None:
            tokens = tokens + self.dino_embed(x_dino.to(tokens.dtype))  # [B, N, D]
        tokens = tokens + self._positions(rows, cols)  # [B, N, D]
        # 2. Conditioning from time and context.
        condition = self._conditioning(t, interval, context)  # [B, D]
        # 3. The adaLN blocks.
        for block in self.blocks:
            tokens = block(tokens, condition)  # [B, N, D]
        # 4. Back to pixels (and optional DINOv2 patch velocities).
        normed = self.final_norm(tokens)  # [B, N, D]
        patches = self.unpatch_embed(normed)  # [B, N, p*p*out_C]
        patches = patches.reshape(batch, rows, cols, p, p, self.out_channels)  # [B, rows, cols, p, p, out_C]
        patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, out_C, rows, p, cols, p]
        spatial_out = patches.reshape(batch, self.out_channels, height, width)  # [B, out_C, H, W]
        if x_dino is not None and self.dino_head is not None:
            dino_out = self.dino_head(normed)  # [B, N, dino_dim]
            return spatial_out, dino_out
        return spatial_out
