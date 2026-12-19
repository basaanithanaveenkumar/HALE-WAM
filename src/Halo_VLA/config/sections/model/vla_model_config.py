"""``model``: single-choice Halo-VLA architecture with cross-component validation."""

from __future__ import annotations

from pydantic import Field, model_validator

from Halo_VLA.config.sections.base import VLASection
from Halo_VLA.config.sections.dual_system import DualSystemSection
from Halo_VLA.config.sections.vision import LiftingConfig, ProjectorConfig, VisionConfig
from Halo_VLA.exceptions import HaloVLAConfigError

from .action_config import ActionConfig
from .consistency_config import ConsistencyConfig
from .llm_config import LLMConfig
from .world_model_config import WorldModelConfig


class VLAModelConfig(VLASection):
    """Single-choice architecture slots for Halo-VLA (vision, projector, lifter, llm, action, world_model, consistency)."""

    OVERRIDES = {
        "latent_dim": "emb_dim",
        "pretrained_lora": "pretrained_lora",
        "pretrained_lora_r": "pretrained_lora_r",
        "pretrained_lora_alpha": "pretrained_lora_alpha",
        "pretrained_lora_dropout": "pretrained_lora_dropout",
    }

    #: shared internal VLA latent width connecting vision, state, action, world model, and LLM bridges
    latent_dim: int = Field(512, gt=0)
    #: freeze pretrained non-LLM layers and fine-tune with LoRA (midtrain & RL stages)
    pretrained_lora: bool = False
    pretrained_lora_r: int = Field(16, gt=0)
    pretrained_lora_alpha: int = Field(32, gt=0)
    pretrained_lora_dropout: float = Field(0.05, ge=0.0, lt=1.0)
    #: single choice per module slot
    vision: VisionConfig = Field(default_factory=VisionConfig)
    projector: ProjectorConfig = Field(default_factory=ProjectorConfig)
    lifter: LiftingConfig = Field(default_factory=LiftingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    consistency: ConsistencyConfig = Field(default_factory=ConsistencyConfig)
    dual_system: DualSystemSection = Field(default_factory=DualSystemSection)

    @model_validator(mode="after")
    def _validate_cross_choices(self) -> VLAModelConfig:
        is_omni = self.llm.choice in ("lfm3-omni-2b", "omni")

        if self.vision.choice == "none" and self.projector.choice != "none":
            raise HaloVLAConfigError(
                "model.projector.choice must be 'none' when model.vision.choice is 'none'"
            )
        if self.vision.choice != "none" and self.projector.choice == "none":
            raise HaloVLAConfigError(
                "model.projector.choice cannot be 'none' when a vision encoder is chosen"
            )

        if is_omni:
            if self.vision.choice != "none":
                raise HaloVLAConfigError(
                    f"model.llm.choice={self.llm.choice!r} uses its native vision tower; "
                    "set model.vision.choice: none (and model.projector.choice: none)"
                )
            if self.lifter.choice != "none" and not self.llm.omni_allow_lifting_before_projector:
                raise HaloVLAConfigError(
                    f"model.llm.choice={self.llm.choice!r} forbids 3D lifting unless "
                    "model.llm.omni_allow_lifting_before_projector: true"
                )
        elif self.vision.choice == "none":
            raise HaloVLAConfigError(
                "model.vision.choice='none' is only valid with an end-to-end Omni backbone (lfm3-omni-2b)"
            )

        if self.lifter.projector is not None:
            if self.lifter.projector.choice == "none":
                raise HaloVLAConfigError(
                    "model.lifter.projector.choice cannot be 'none' when a 3D lifter is configured"
                )
            if "choice" in self.projector.model_fields_set and self.projector.choice != self.lifter.projector.choice:
                raise HaloVLAConfigError(
                    f"conflicting projector choices: model.projector.choice={self.projector.choice!r} vs "
                    f"model.lifter.projector.choice={self.lifter.projector.choice!r}"
                )

        if self.consistency.choice != "none":
            if self.world_model.choice != "meanflow_dit":
                raise HaloVLAConfigError(
                    "model.consistency requires an active world model (model.world_model.choice: meanflow_dit)"
                )
            if "depth" not in self.world_model.targets:
                raise HaloVLAConfigError(
                    "model.consistency requires 'depth' in model.world_model.targets"
                )
        return self
