"""Diffusion Transformer for image-like data (frames, depth, flow)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from Halo_VLA.core.ports.port_spec import PortSpec
from Halo_VLA.core.registry import MODELS
from Halo_VLA.nn.blocks import DiTBlock, SpatialContextCrossAttention, TemporalDiTBlock
from Halo_VLA.nn.blocks.heads import (
    ConvPatchDecoder,
    ModalityPixelHead,
    RepaProjector,
)
from Halo_VLA.nn.layers.positional import ScalarTimestepEmbedder


@MODELS.register_module(name="dit")
class DiT(nn.Module):
    """``noisy image -> patches -> adaLN blocks conditioned on time and context -> image``.

    Args:
        config: ``HaloVLMConfig`` (its ``dit_*`` fields and ``emb_dim``).
    """

    input_ports = (
        PortSpec("x", ("B", "C", "H", "W"), "floating"),
        PortSpec("t", ("B",), "floating"),
        PortSpec("context", ("B", "D_ctx"), "floating", optional=True),
        PortSpec("interval", ("B",), "floating", optional=True),
    )
    output_ports = (
        PortSpec("velocity", ("B", "C_out", "H", "W"), "floating"),
        PortSpec("aux_tokens", ("B", "N", "D_aux"), "floating", optional=True),
    )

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
        self.dino_alignment = str(getattr(config, "dit_dino_alignment", "joint_flow"))
        self.dino_embed: nn.Linear | None = None
        self.dino_head: nn.Linear | None = None
        self.repa_projector: RepaProjector | None = None
        self.repa_layer = max(0, self.depth // 2 - 1)
        if self.dino_dim > 0 and self.dino_alignment == "repa":
            self.repa_projector = RepaProjector(
                hidden_size, self.dino_dim, bottleneck_dim=min(256, hidden_size)
            )
        elif self.dino_dim > 0:
            self.dino_embed = nn.Linear(self.dino_dim, hidden_size)
            self.dino_head = nn.Linear(hidden_size, self.dino_dim)

        # Mid-stack bottleneck spatial+action cross-attention and 1-D temporal self-attention.
        self.mid_attn_layer = max(0, self.depth // 2 - 1)
        self.last_intermediate_tokens: torch.Tensor | None = None
        self.mid_spatial_cross_attn: SpatialContextCrossAttention | None = (
            SpatialContextCrossAttention(
                hidden_size,
                config.emb_dim,
                inner_dim=min(192, hidden_size),
                dropout=dit_drop,
            )
            if bool(getattr(config, "dit_spatial_cross_attn", False))
            else None
        )
        self.mid_temporal_attn: TemporalDiTBlock | None = (
            TemporalDiTBlock(
                hidden_size,
                inner_dim=min(192, hidden_size),
                dropout=dit_drop,
            )
            if bool(getattr(config, "dit_temporal_attn", False))
            else None
        )

        # Optional per-modality lightweight pixel refinement heads after unpatchification.
        self.decoder_type = str(getattr(config, "dit_decoder_type", "patch_linear"))
        raw_slices = dict(getattr(config, "dit_modality_slices", {}) or {})
        self.modality_slices: dict[str, tuple[int, int]] = {
            str(k): (int(v[0]), int(v[1])) for k, v in raw_slices.items()
        }
        self.conv_decoder: ConvPatchDecoder | None = None
        self.modality_heads: nn.ModuleDict | None = None
        if self.decoder_type == "conv_decoder":
            self.conv_decoder = ConvPatchDecoder(
                hidden_size,
                self.out_channels,
                modality_slices=self.modality_slices or None,
                upsampler=str(getattr(config, "dit_upsampler", "bilinear")),
            )
        elif bool(getattr(config, "dit_modality_decoders", False)) and self.modality_slices:
            self.modality_heads = nn.ModuleDict(
                {
                    name: ModalityPixelHead(stop - start, hidden_channels=32)
                    for name, (start, stop) in self.modality_slices.items()
                    if stop > start
                }
            )

        # Optional present-frame spatial feature highway (ControlNet/ReferenceNet style).
        self.spatial_highway_channels = int(getattr(config, "dit_spatial_highway_channels", 0))
        self.spatial_highway_embed: nn.Conv2d | None = None
        self.spatial_highway_gate: nn.Parameter | None = None
        if self.spatial_highway_channels > 0:
            self.spatial_highway_embed = nn.Conv2d(
                self.spatial_highway_channels,
                hidden_size,
                kernel_size=patch_size,
                stride=patch_size,
            )
            gate_init = float(getattr(config, "dit_spatial_highway_gate_init", 0.0))
            self.spatial_highway_gate = nn.Parameter(torch.full((1,), gate_init))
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
        x_highway: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
        return_repa: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict a velocity.

        Args:
            x: noisy input ``[B, C, H, W]`` at time ``t``.
            t: timesteps ``[B]``: the start of the interval.
            context: conditioning ``[B, emb_dim]`` or ``None``.
            interval: interval lengths ``[B]``; ``None`` means 0, the instantaneous velocity.
            x_dino: optional noisy DINOv2 patch tokens ``[B, N, dino_dim]`` at time ``t``.
            x_highway: optional present-frame spatial tensor ``[B, C_hw, H, W]`` injected via a
                gated residual highway.
            context_tokens: optional unpooled spatial + action tokens ``[B, L_ctx, emb_dim]``
                cross-attended at the DiT midpoint.
            num_frames: predicted frame count ``F`` when ``B = batch_size * F`` for 1-D temporal
                self-attention across frames.
            return_repa: when ``True`` and ``repa_projector`` is configured, also return
                intermediate REPA token projections ``[B, N, dino_dim]``.

        Returns:
            ``[B, out_C, H, W]``, ``(spatial, repa_proj)`` when ``return_repa``, or
            ``(spatial [B, out_C, H, W], dino [B, N, dino_dim])`` when ``x_dino`` is provided.
        """
        batch, _, height, width = x.shape
        p = self.patch_size
        # 1. Patchify and add positions (plus optional DINOv2 latent tokens and spatial highway).
        grid = self.patch_embed(x)  # [B, D, H/p, W/p]
        rows, cols = grid.shape[2], grid.shape[3]
        tokens = grid.flatten(2).transpose(1, 2)  # [B, N, D]
        if x_highway is not None and self.spatial_highway_embed is not None and self.spatial_highway_gate is not None:
            hw_in = x_highway.to(dtype=grid.dtype)  # [B, C_hw, H_in, W_in]
            if hw_in.shape[-2:] != (height, width):
                hw_in = F.interpolate(hw_in, size=(height, width), mode="bilinear", align_corners=False)  # [B, C_hw, H, W]
            hw_grid = self.spatial_highway_embed(hw_in)  # [B, D, H/p, W/p]
            hw_tokens = hw_grid.flatten(2).transpose(1, 2)  # [B, N, D]
            tokens = tokens + self.spatial_highway_gate.to(tokens.dtype) * hw_tokens  # [B, N, D]
        if x_dino is not None and self.dino_embed is not None:
            tokens = tokens + self.dino_embed(x_dino.to(tokens.dtype))  # [B, N, D]
        tokens = tokens + self._positions(rows, cols)  # [B, N, D]
        # 2. Conditioning from time and context.
        condition = self._conditioning(t, interval, context)  # [B, D]
        # 3. The adaLN blocks, plus mid-stack spatial cross-attn, temporal attn, and REPA hook.
        repa_out: torch.Tensor | None = None
        for idx, block in enumerate(self.blocks):
            tokens = block(tokens, condition)  # [B, N, D]
            if idx == self.mid_attn_layer:
                if not torch._C._functorch.is_functorch_wrapped_tensor(tokens):
                    self.last_intermediate_tokens = tokens
                if self.mid_spatial_cross_attn is not None and context_tokens is not None:
                    tokens = self.mid_spatial_cross_attn(tokens, context_tokens)  # [B, N, D]
                if self.mid_temporal_attn is not None and num_frames > 1:
                    tokens = self.mid_temporal_attn(tokens, num_frames=num_frames)  # [B, N, D]
            if return_repa and self.repa_projector is not None and idx == self.repa_layer:
                repa_out = self.repa_projector(tokens)  # [B, N, dino_dim]
        # 4. Back to pixels (linear unpatchify or overlapping conv decoder).
        normed = self.final_norm(tokens)  # [B, N, D]
        if self.conv_decoder is not None:
            spatial_out = self.conv_decoder(normed, rows, cols, height, width)  # [B, out_C, H, W]
            # Convert clean-target prediction x1_hat to rectified-flow velocity (JiT / MeanFlow-x)
            # so the smooth conv decoder never has to regress pixel-level white noise (-x0).
            denom = (1.0 - t).clamp(min=0.05).view(-1, 1, 1, 1).to(spatial_out.dtype)  # [B, 1, 1, 1]
            spatial_out = (spatial_out - x.to(spatial_out.dtype)) / denom  # [B, out_C, H, W]
        else:
            patches = self.unpatch_embed(normed)  # [B, N, p*p*out_C]
            patches = patches.reshape(batch, rows, cols, p, p, self.out_channels)  # [B, rows, cols, p, p, out_C]
            patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, out_C, rows, p, cols, p]
            spatial_out = patches.reshape(batch, self.out_channels, height, width)  # [B, out_C, H, W]
            if self.modality_heads is not None and self.modality_slices:
                refined: list[torch.Tensor] = []
                for name, (start, stop) in sorted(self.modality_slices.items(), key=lambda kv: kv[1][0]):
                    part = spatial_out[:, start:stop]  # [B, C_m, H, W]
                    if name in self.modality_heads:
                        part = self.modality_heads[name](part)  # [B, C_m, H, W]
                    refined.append(part)
                spatial_out = torch.cat(refined, dim=1)  # [B, out_C, H, W]
        if return_repa and repa_out is not None:
            return spatial_out, repa_out
        if x_dino is not None and self.dino_head is not None:
            dino_out = self.dino_head(normed)  # [B, N, dino_dim]
            return spatial_out, dino_out
        return spatial_out
