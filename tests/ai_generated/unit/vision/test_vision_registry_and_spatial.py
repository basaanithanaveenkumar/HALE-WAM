"""Unit tests for plug-and-play vision encoders (FastViT, spatial grid extraction)."""

from __future__ import annotations

import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.vision_encoders import (
    VISION_ENCODERS,
    build_vision_encoder,
    encode_spatial_features,
    tokens_to_spatial_grid,
)


def test_fastvit_t8_tokens_and_spatial() -> None:
    """FastViT-T8 builds offline, emits 2D spatial maps and flattened patch tokens."""
    assert "fastvit_t8" in VISION_ENCODERS
    assert "fastvit_sa12" in VISION_ENCODERS
    assert "internvit_300m" in VISION_ENCODERS
    assert "dinov2_small" in VISION_ENCODERS
    cfg = HaloVLMConfig(vision_encoder="fastvit_t8", vision_pretrained=False, img_size=224)
    encoder, info = build_vision_encoder(cfg)
    x = torch.randn(1, 3, 224, 224)
    tokens = encoder(x)
    spatial = encode_spatial_features(encoder, x)
    assert tokens.dim() == 3
    assert spatial.dim() == 4
    assert tokens.shape[-1] == info.output_dim == spatial.shape[1]
    assert tokens.shape[1] == spatial.shape[2] * spatial.shape[3]


def test_tokens_to_spatial_grid_drops_cls() -> None:
    """Leading CLS token is stripped so (B, 1 + 14*14, C) reshapes to (B, C, 14, 14)."""
    tokens = torch.randn(2, 197, 384)
    grid = tokens_to_spatial_grid(tokens)
    assert grid.shape == (2, 384, 14, 14)
