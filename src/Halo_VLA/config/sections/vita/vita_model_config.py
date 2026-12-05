"""Sizes of the toy VITA policy."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class VitaModelConfig(StrictModel):
    """Toy sizes; the released LIBERO policy uses a 512-d latent, 16 queries in 4 layers of width
    512 with 8 heads, decoder channels 256/256/192/128/64, and a 30-layer, 1024-wide action
    transformer with 24 heads of 128."""

    latent_dim: int = 64
    video_dim: int = 128
    text_dim: int = 128
    source_width: int = 128
    num_queries: int = 16
    source_layers: int = 2
    source_heads: int = 4
    source_ffn_dim: int = 512
    encoder_hidden_dim: int = 64
    decoder_channels: list[int] = Field(default_factory=lambda: [64, 64, 48, 32, 24])
    velocity_width: int = 256
    velocity_layers: int = 3
    velocity_heads: int = 4
    velocity_head_dim: int = 64
    velocity_ffn_dim: int = 512
    frequency_dim: int = 64
