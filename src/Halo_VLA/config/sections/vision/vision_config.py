"""Vision tower, spatial lifting, and projector."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection

from .gated_cross_attention_config import GatedCrossAttentionConfig
from .lifting_config import LiftingConfig
from .qformer_config import QFormerConfig
from .vit_config import ViTConfig


class VisionConfig(VLASection):
    """Vision tower, optional 2D -> 3D/BEV lifting, and trainable projector."""

    ARGS = {
        "encoder": "vision_encoder",
        "model_id": "vision_model_id",
        "freeze_encoder": "vision_freeze",
        "projector_type": "projector_type",
    }
    OVERRIDES = {
        "image_size": "img_size",
        "pretrained": "vision_pretrained",
        "projector_vision_dim": "proj_vision_dim",
        "projector_llm_dim": "proj_llm_dim",
    }

    encoder: str = "vit"
    model_id: str | None = None
    pretrained: bool = True
    image_size: int = 224
    freeze_encoder: bool | None = None
    projector_type: Literal["mlp", "qformer", "gated_cross_attention"] = "mlp"
    projector_vision_dim: int | None = None
    projector_llm_dim: int | None = None
    lifting: LiftingConfig = Field(default_factory=LiftingConfig)
    vit: ViTConfig = Field(default_factory=ViTConfig)
    qformer: QFormerConfig = Field(default_factory=QFormerConfig)
    gated_cross_attention: GatedCrossAttentionConfig = Field(default_factory=GatedCrossAttentionConfig)
