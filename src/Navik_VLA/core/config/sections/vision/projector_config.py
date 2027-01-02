"""``model.projector``: single choice of vision-to-decoder token projector."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection

from .gated_cross_attention_config import GatedCrossAttentionConfig
from .qformer_config import QFormerConfig


class ProjectorConfig(VLASection):
    """Vision-to-LLM projector choice (``mlp``, ``qformer``, ``gated_cross_attention``, or ``from_llm``)."""

    ARGS = {
        "finetune": "finetune_projector",
    }
    OVERRIDES = {
        "vision_dim": "proj_vision_dim",
        "llm_dim": "proj_llm_dim",
    }

    #: trainable vision -> VLA latent bridge: mlp | pixel_unshuffle | qformer | gated_cross_attention | from_llm (native VLM)
    choice: Literal["mlp", "pixel_unshuffle", "qformer", "gated_cross_attention", "from_llm", "none"] = "pixel_unshuffle"
    #: true to finetune the vision-to-LLM projector, false to freeze it
    finetune: bool = True
    #: input feature dim (null = auto from vision encoder or lifter)
    vision_dim: int | None = Field(None, gt=0)
    #: output token dim (null = model.latent_dim)
    llm_dim: int | None = Field(None, gt=0)
    #: BLIP-2 query transformer settings (only when choice=qformer)
    qformer: QFormerConfig = Field(default_factory=QFormerConfig)
    #: Flamingo gated cross-attention settings (only when choice=gated_cross_attention)
    gated_cross_attention: GatedCrossAttentionConfig = Field(default_factory=GatedCrossAttentionConfig)

    @model_validator(mode="after")
    def _validate_choice(self) -> ProjectorConfig:
        allowed_by_choice = {
            "from_llm": {"finetune"},
            "none": {"finetune"},
            "mlp": {"finetune", "vision_dim", "llm_dim"},
            "pixel_unshuffle": {"finetune", "vision_dim", "llm_dim"},
            "qformer": {"finetune", "vision_dim", "llm_dim", "qformer"},
            "gated_cross_attention": {"finetune", "vision_dim", "llm_dim", "gated_cross_attention"},
        }
        self._require_allowed_fields("model.projector", self.choice, allowed_by_choice[self.choice])
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        if "choice" in self.model_fields_set and self.choice not in ("from_llm", "none"):
            out["projector_type"] = self.choice
        return out
