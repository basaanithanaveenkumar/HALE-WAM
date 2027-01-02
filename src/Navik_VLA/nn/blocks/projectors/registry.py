"""``NavikVLMConfig.proj_type`` -> vision projector builder."""

from __future__ import annotations

from typing import Any

from hale_core.registry import NamedRegistry
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.blocks.projectors.gated_cross_attention_projector import (
    GatedCrossAttentionProjector,
)
from Navik_VLA.nn.blocks.projectors.image_projector import ImageProjector
from Navik_VLA.nn.blocks.projectors.pixel_unshuffle_projector import PixelUnshuffleProjector
from Navik_VLA.nn.blocks.projectors.qformer import QFormer

#: ``config.proj_type`` -> builder ``(config, vision_dim, llm_dim) -> nn.Module``.
IMAGE_PROJECTORS = NamedRegistry("image projector")


@IMAGE_PROJECTORS.register_module(name="mlp")
def _build_mlp_projector(config: Any, vision_dim: int, llm_dim: int) -> nn.Module:
    return ImageProjector(vision_dim=vision_dim, llm_dim=llm_dim)


@IMAGE_PROJECTORS.register_module(name="pixel_unshuffle")
def _build_pixel_unshuffle_projector(config: Any, vision_dim: int, llm_dim: int) -> nn.Module:
    return PixelUnshuffleProjector(vision_dim=vision_dim, llm_dim=llm_dim)


@IMAGE_PROJECTORS.register_module(name="qformer")
def _build_qformer_projector(config: Any, vision_dim: int, llm_dim: int) -> nn.Module:
    return QFormer(
        vision_dim,
        llm_dim,
        num_queries=config.qformer_num_queries,
        hidden_dim=config.qformer_hidden_dim,
        num_layers=config.qformer_num_layers,
        num_heads=config.qformer_num_heads,
        cross_attention_freq=config.qformer_cross_attention_freq,
        ffn_mult=config.qformer_ffn_mult,
        dropout=config.qformer_dropout,
    )


@IMAGE_PROJECTORS.register_module(name="gated_cross_attention")
def _build_gated_xattn_projector(config: Any, vision_dim: int, llm_dim: int) -> nn.Module:
    return GatedCrossAttentionProjector(
        vision_dim,
        llm_dim,
        num_latents=config.gated_xattn_num_latents,
        hidden_dim=config.gated_xattn_hidden_dim,
        num_layers=config.gated_xattn_num_layers,
        num_heads=config.gated_xattn_num_heads,
        ffn_mult=config.gated_xattn_ffn_mult,
        dropout=config.gated_xattn_dropout,
        gate_init=config.gated_xattn_gate_init,
    )


#: every registered projector name (kept for callers that validate against it)
PROJECTOR_TYPES = tuple(IMAGE_PROJECTORS)


def build_image_projector(
    config: Any,
    *,
    vision_dim: int | None = None,
    llm_dim: int | None = None,
) -> nn.Module:
    """Build the vision -> decoder projector selected by ``config.proj_type``.

    Raises:
        NavikVLAConfigError: for an unregistered ``proj_type``.
    """
    if config.proj_type not in IMAGE_PROJECTORS:
        raise NavikVLAConfigError(f"Unknown proj_type {config.proj_type!r}; expected one of {PROJECTOR_TYPES}")
    in_dim = vision_dim or config.proj_vision_dim or config.emb_dim
    out_dim = llm_dim or config.proj_llm_dim or config.emb_dim
    return IMAGE_PROJECTORS.get(config.proj_type)(config, in_dim, out_dim)
