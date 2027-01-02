"""Weight initialization and optional head builders for the DiT backbone."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from Navik_VLA.nn.blocks import SpatialContextCrossAttention, TemporalDiTBlock
from Navik_VLA.nn.blocks.heads import ConvPatchDecoder, ModalityPixelHead, RepaProjector


class DiTInitializer:
    """Initializes DiT weights (adaLN-Zero) and constructs optional decoder/alignment heads."""

    @staticmethod
    def build_dino_heads(
        config: Any, hidden_size: int
    ) -> tuple[int, str, nn.Linear | None, nn.Linear | None, RepaProjector | None]:
        """Build optional REPA projector or joint-flow DINOv2 input/output heads."""
        dino_dim = int(getattr(config, "dit_dino_dim", 0))
        alignment = str(getattr(config, "dit_dino_alignment", "joint_flow"))
        if dino_dim > 0 and alignment == "repa":
            projector = RepaProjector(
                hidden_size, dino_dim, bottleneck_dim=min(256, hidden_size)
            )
            return dino_dim, alignment, None, None, projector
        if dino_dim > 0:
            return dino_dim, alignment, nn.Linear(dino_dim, hidden_size), nn.Linear(hidden_size, dino_dim), None
        return dino_dim, alignment, None, None, None

    @staticmethod
    def build_mid_attention(
        config: Any, hidden_size: int, dropout: float
    ) -> tuple[SpatialContextCrossAttention | None, TemporalDiTBlock | None]:
        """Build optional midpoint spatial cross-attention and temporal self-attention blocks."""
        inner = min(192, hidden_size)
        cross = (
            SpatialContextCrossAttention(hidden_size, config.emb_dim, inner_dim=inner, dropout=dropout)
            if bool(getattr(config, "dit_spatial_cross_attn", False))
            else None
        )
        temporal = (
            TemporalDiTBlock(hidden_size, inner_dim=inner, dropout=dropout)
            if bool(getattr(config, "dit_temporal_attn", False))
            else None
        )
        return cross, temporal

    @staticmethod
    def build_pixel_decoder(
        config: Any, hidden_size: int, out_channels: int
    ) -> tuple[str, dict[str, tuple[int, int]], ConvPatchDecoder | None, nn.ModuleDict | None]:
        """Build optional overlapping conv decoder or per-modality pixel refinement heads."""
        decoder_type = str(getattr(config, "dit_decoder_type", "patch_linear"))
        raw_slices = dict(getattr(config, "dit_modality_slices", {}) or {})
        slices: dict[str, tuple[int, int]] = {
            str(k): (int(v[0]), int(v[1])) for k, v in raw_slices.items()
        }
        if decoder_type == "conv_decoder":
            decoder = ConvPatchDecoder(
                hidden_size,
                out_channels,
                modality_slices=slices or None,
                upsampler=str(getattr(config, "dit_upsampler", "bilinear")),
            )
            return decoder_type, slices, decoder, None
        if bool(getattr(config, "dit_modality_decoders", False)) and slices:
            heads = nn.ModuleDict(
                {
                    name: ModalityPixelHead(stop - start, hidden_channels=32)
                    for name, (start, stop) in slices.items()
                    if stop > start
                }
            )
            return decoder_type, slices, None, heads
        return decoder_type, slices, None, None

    @staticmethod
    def apply_weights(model: nn.Module) -> None:
        """Apply Xavier init to linears and zero init to adaLN-Zero gates and output heads."""
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        for block in model.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(model.context_gate.bias, 0)
        # Interval starts at zero effect so u(z, r, t) begins as the instantaneous velocity.
        nn.init.constant_(model.interval_embed.mlp[-1].weight, 0)
        nn.init.constant_(model.interval_embed.mlp[-1].bias, 0)
        nn.init.constant_(model.unpatch_embed.weight, 0)
        if model.dino_head is not None:
            nn.init.constant_(model.dino_head.weight, 0)
