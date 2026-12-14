"""``model.llm``: the language decoder - built-in, LFM3, Omni, or any HaleBlocks LLM."""

from __future__ import annotations

from typing import Any

from pydantic import field_validator

from Halo_VLA.config.sections.base import VLASection
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.models.llm_registry import register_hale_wam_llms


class LLMConfig(VLASection):
    """Which LLM is the VLA's decoder and how it is fine-tuned."""

    ARGS = {
        "backbone": "llm_backbone",
        "model_id": "llm_model_id",
        "checkpoint": "llm_checkpoint",
        "dtype": "llm_dtype",
        "lora_r": "llm_lora_r",
        "lora_alpha": "llm_lora_alpha",
        "lora_dropout": "llm_lora_dropout",
        "gradient_checkpointing": "llm_gradient_checkpointing",
        "attn_implementation": "llm_attn_implementation",
    }
    OVERRIDES = {
        "lora_target_modules": "llm_lora_target_modules",
        "trust_remote_code": "llm_trust_remote_code",
        "omni_allow_lifting_before_projector": "omni_allow_lifting_before_projector",
    }

    backbone: str | None = None
    model_id: str | None = None
    checkpoint: str | None = None
    dtype: str = "bfloat16"
    freeze_llm: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] | None = None
    lora_train_embeddings: bool = True
    gradient_checkpointing: bool = False
    attn_implementation: str | None = "sdpa"
    trust_remote_code: bool | None = None
    omni_allow_lifting_before_projector: bool = False

    @field_validator("backbone")
    @classmethod
    def _known_backbone(cls, name: str | None) -> str | None:
        if name in (None, "custom"):
            return name
        register_hale_wam_llms()
        from hale_core.nn.llm import is_registered, list_llm_backbones

        if not is_registered(name):
            raise HaloVLAConfigError(
                f"unknown LLM backbone {name!r}; choose one of {list_llm_backbones()} or 'custom'"
            )
        return name

    @field_validator("dtype")
    @classmethod
    def _known_dtype(cls, dtype: str) -> str:
        if dtype not in ("float32", "float16", "bfloat16"):
            raise HaloVLAConfigError(f"dtype must be float32, float16 or bfloat16, got {dtype!r}")
        return dtype

    @property
    def finetune(self) -> str:
        return "lora" if self.use_lora else ("frozen" if self.freeze_llm else "full")

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        given = self.model_fields_set
        if given & {"use_lora", "freeze_llm"}:
            out["llm_finetune"] = self.finetune
        if "lora_train_embeddings" in given:
            out["llm_freeze_embeddings"] = not self.lora_train_embeddings
        return out
