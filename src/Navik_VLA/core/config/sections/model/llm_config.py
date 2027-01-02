"""``model.llm``: single choice of decoder backbone (``navik_decoder``, ``navik_mot``, or pretrained LLM/Omni)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.llm_registry import register_hale_wam_llms

from .navik_decoder_config import NavikDecoderConfig

_BUILTIN_CHOICES: frozenset[str] = frozenset({"navik_decoder", "navik_mot"})
_PRETRAINED_BASE_FIELDS: frozenset[str] = frozenset({
    "model_id",
    "dtype",
    "finetune",
    "use_lora",
    "freeze_llm",
    "gradient_checkpointing",
    "attn_implementation",
    "trust_remote_code",
})
_LORA_FIELDS: frozenset[str] = frozenset({
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_target",
    "lora_target_modules",
    "lora_train_embeddings",
    "molora_enabled",
    "molora_num_experts",
    "molora_top_k",
    "molora_routing",
    "molora_router_temp",
    "molora_router_noise",
    "molora_balance_loss_weight",
    "molora_z_loss_weight",
})


class LLMConfig(VLASection):
    """Language / causal decoder backbone choice and its active settings."""

    ARGS = {
        "model_id": "llm_model_id",
        "checkpoint": "llm_checkpoint",
        "dtype": "llm_dtype",
        "lora_r": "llm_lora_r",
        "lora_alpha": "llm_lora_alpha",
        "lora_dropout": "llm_lora_dropout",
        "lora_target": "llm_lora_target",
        "molora_enabled": "llm_molora_enabled",
        "molora_num_experts": "llm_molora_num_experts",
        "molora_top_k": "llm_molora_top_k",
        "molora_routing": "llm_molora_routing",
        "molora_router_temp": "llm_molora_router_temp",
        "molora_router_noise": "llm_molora_router_noise",
        "molora_balance_loss_weight": "llm_molora_balance_loss_weight",
        "molora_z_loss_weight": "llm_molora_z_loss_weight",
        "gradient_checkpointing": "llm_gradient_checkpointing",
        "attn_implementation": "llm_attn_implementation",
    }
    OVERRIDES = {
        "lora_target": "llm_lora_target",
        "lora_target_modules": "llm_lora_target_modules",
        "trust_remote_code": "llm_trust_remote_code",
    }

    #: decoder choice: navik_decoder | navik_mot | visionpsy2-490m | smolvlm2-256m | qwen3.5-0.8b | slm4all-v1 | ...
    choice: str = "slm4all-v1"
    #: from-scratch transformer & MoE settings (only for navik_decoder / navik_mot)
    navik_decoder: NavikDecoderConfig = Field(default_factory=NavikDecoderConfig)

    #: HF repo / local path override (required for choice=custom)
    model_id: str | None = None
    #: NavikDiffusionLLM .pt checkpoint (only for hale-* backbones)
    checkpoint: str | None = None
    #: LLM weight/compute precision
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    #: adaptation mode: lora | full | frozen (replaces contradicting use_lora / freeze_llm flags)
    finetune: Literal["lora", "full", "frozen"] = "lora"
    #: legacy optional aliases (cannot be combined with finetune or both set true)
    use_lora: bool | None = None
    freeze_llm: bool | None = None
    #: LoRA rank, scaling alpha, dropout, LLaMA-Factory lora_target ("all" / "q_proj,v_proj" / presets),
    #: explicit target_modules list, and embedding training (only when use_lora=true)
    lora_r: int = Field(16, ge=1)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.05, ge=0.0, lt=1.0)
    lora_target: str | list[str] | None = None
    lora_target_modules: list[str] | None = None
    lora_train_embeddings: bool = True
    #: optional Mixture of LoRAs (MoLoRA) routing over K low-rank adapters (disabled by default)
    molora_enabled: bool = False
    molora_num_experts: int = Field(4, ge=1)
    molora_top_k: int = Field(2, ge=1)
    molora_routing: Literal["top_k", "soft"] = "top_k"
    molora_router_temp: float = Field(1.0, gt=0.0)
    molora_router_noise: float = Field(0.0, ge=0.0)
    molora_balance_loss_weight: float = Field(0.01, ge=0.0)
    molora_z_loss_weight: float = Field(0.001, ge=0.0)
    #: recompute pretrained LLM activations during backward pass
    gradient_checkpointing: bool = False
    #: attention backend (use eager for Gemma)
    attn_implementation: str | None = "sdpa"
    #: allow HF custom modeling code (null = auto for custom models)
    trust_remote_code: bool | None = None

    @model_validator(mode="after")
    def _validate_choice(self) -> LLMConfig:
        if self.choice.lower().startswith("lfm"):
            raise NavikVLAConfigError(
                f"LLM choice {self.choice!r} is archived on branch 'archive/lfm-models' due to license restrictions; "
                "use an Apache-2.0 backbone such as 'visionpsy2-490m', 'smolvlm2-256m', 'qwen3.5-0.8b', or 'slm4all-v1'"
            )
        if self.choice in _BUILTIN_CHOICES:
            self._require_allowed_fields("model.llm", self.choice, {"navik_decoder"})
            return self

        if self.choice != "custom":
            register_hale_wam_llms()
            from hale_core.nn.llm import is_registered, list_llm_backbones

            if not is_registered(self.choice):
                raise NavikVLAConfigError(
                    f"unknown LLM choice {self.choice!r}; choose 'navik_decoder', 'navik_mot', "
                    f"'custom', or one of {list_llm_backbones()}"
                )
        elif not self.model_id:
            raise NavikVLAConfigError("model.llm choice='custom' requires model.llm.model_id")

        if self.use_lora is True and self.freeze_llm is True:
            raise NavikVLAConfigError(
                "contradicting model.llm flags: use_lora=true and freeze_llm=true cannot both be true; "
                "use model.llm.finetune: 'lora' | 'full' | 'frozen'"
            )
        if "finetune" in self.model_fields_set and (self.use_lora is not None or self.freeze_llm is not None):
            raise NavikVLAConfigError(
                "specify either model.llm.finetune or legacy use_lora/freeze_llm, not both"
            )
        if "finetune" not in self.model_fields_set:
            if self.use_lora is True:
                self.finetune = "lora"
            elif self.freeze_llm is True:
                self.finetune = "frozen"
            elif self.use_lora is False:
                self.finetune = "full"

        allowed = set(_PRETRAINED_BASE_FIELDS)
        if self.finetune == "lora":
            allowed |= _LORA_FIELDS
        if self.choice.startswith("hale-"):
            allowed.add("checkpoint")
        self._require_allowed_fields("model.llm", self.choice, allowed)
        if self.lora_target is not None and self.lora_target_modules is not None:
            raise NavikVLAConfigError(
                "specify either model.llm.lora_target or model.llm.lora_target_modules, not both"
            )
        if self.molora_top_k > self.molora_num_experts:
            raise NavikVLAConfigError(
                f"model.llm.molora_top_k ({self.molora_top_k}) cannot exceed "
                f"molora_num_experts ({self.molora_num_experts})"
            )
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        given = self.model_fields_set
        if "choice" in given:
            out["llm_backbone"] = None if self.choice in _BUILTIN_CHOICES else self.choice
        if self.choice not in _BUILTIN_CHOICES:
            if given & {"finetune", "use_lora", "freeze_llm"}:
                out["llm_finetune"] = self.finetune
            if "lora_train_embeddings" in given:
                out["llm_freeze_embeddings"] = not self.lora_train_embeddings
        return out

    def model_overrides(self) -> dict[str, Any]:
        out = super().model_overrides()
        if "choice" in self.model_fields_set:
            out["use_mot"] = self.choice == "navik_mot"
        return out
