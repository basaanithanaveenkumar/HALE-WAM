"""``model.vision``: single choice of vision encoder (``navik_vit``, pretrained tower, or ``none``)."""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.exceptions import NavikVLAConfigError

from .vit_config import ViTConfig

#: Registered non-ViT encoder names allowed without importing heavy model backends prematurely.
PRETRAINED_VISION_CHOICES: frozenset[str] = frozenset({
    "siglip",
    "siglip2",
    "clip",
    "dinov2_small",
    "dinov2_base",
    "internvit_300m",
    "fastvit_t8",
    "fastvit_sa12",
    "convnext_tiny",
    "eva02_tiny",
    "pe_core_tiny",
    "pe_core_small",
    "pe_core_base",
    "pe_core_large",
    "pe_core_gigantic",
    "pe_lang_large",
    "pe_lang_gigantic",
    "pe_spatial_tiny",
    "pe_spatial_small",
    "pe_spatial_base",
    "pe_spatial_large",
    "pe_spatial_gigantic",
    "timm",
})


class VisionConfig(VLASection):
    """Single-choice vision tower configuration."""

    ARGS = {
        "model_id": "vision_model_id",
        "freeze_encoder": "vision_freeze",
    }
    OVERRIDES = {
        "image_size": "img_size",
        "pretrained": "vision_pretrained",
    }

    #: vision tower: navik_vit (from scratch) | fastvit_t8 | fastvit_sa12 | siglip | dinov2_* | from_llm (native VLM)
    choice: str = "navik_vit"
    #: input image resolution (HxW)
    image_size: int = Field(224, gt=0)
    #: HF repo or timm model name override (required for choice=timm)
    model_id: str | None = None
    #: load pretrained weights (false for offline tests)
    pretrained: bool = True
    #: null: frozen for pretrained/native towers, trained for navik_vit
    freeze_encoder: bool | None = None
    #: true to finetune the ViT encoder, false to freeze it (null = use freeze_encoder / default)
    finetune: bool | None = None
    #: settings used only when choice=navik_vit
    navik_vit: ViTConfig = Field(default_factory=ViTConfig)

    @model_validator(mode="after")
    def _validate_choice(self) -> VisionConfig:
        valid = {"from_llm", "none", "navik_vit", *PRETRAINED_VISION_CHOICES}
        if self.choice not in valid:
            raise NavikVLAConfigError(
                f"unknown vision choice {self.choice!r}; choose one of {sorted(valid)}"
            )
        if self.finetune is not None and self.freeze_encoder is not None and self.finetune == self.freeze_encoder:
            raise NavikVLAConfigError(
                "conflicting vision flags: set either model.vision.finetune or model.vision.freeze_encoder, not contradictory values"
            )
        if self.choice in ("from_llm", "none"):
            self._require_allowed_fields("model.vision", self.choice, {"finetune", "freeze_encoder"})
        elif self.choice == "navik_vit":
            self._require_allowed_fields(
                "model.vision", self.choice, {"image_size", "finetune", "freeze_encoder", "navik_vit"}
            )
        else:
            self._require_allowed_fields(
                "model.vision", self.choice, {"image_size", "model_id", "pretrained", "finetune", "freeze_encoder"}
            )
            if self.choice == "timm" and not self.model_id:
                raise NavikVLAConfigError("model.vision choice='timm' requires model.vision.model_id")
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        if "choice" in self.model_fields_set:
            if self.choice == "navik_vit":
                out["vision_encoder"] = "vit"
            elif self.choice in ("from_llm", "none"):
                out["vision_encoder"] = "from_llm"
            else:
                out["vision_encoder"] = self.choice
        if self.finetune is not None:
            out["vision_freeze"] = not self.finetune
        return out
