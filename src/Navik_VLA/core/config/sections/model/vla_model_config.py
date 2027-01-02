"""``model``: single-choice Navik-VLA architecture with cross-component validation."""

from __future__ import annotations

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.config.sections.dual_system import DualSystemSection
from Navik_VLA.core.config.sections.vision import LiftingConfig, ProjectorConfig, VisionConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError

from .action_config import ActionConfig
from .consistency_config import ConsistencyConfig
from .llm_config import LLMConfig
from .nimbus_transformer_config import NimbusTransformerConfig
from .world_model_config import WorldModelConfig


class VLAModelConfig(VLASection):
    """Single-choice architecture slots for Navik-VLA (vision, projector, lifter, llm, action, world_model, consistency)."""

    OVERRIDES = {
        "latent_dim": "emb_dim",
    }

    #: shared internal VLA latent width connecting vision, state, action, world model, and LLM bridges
    latent_dim: int = Field(512, gt=0)
    #: single choice per module slot
    vision: VisionConfig = Field(default_factory=VisionConfig)
    projector: ProjectorConfig = Field(default_factory=ProjectorConfig)
    lifter: LiftingConfig = Field(default_factory=LiftingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    consistency: ConsistencyConfig = Field(default_factory=ConsistencyConfig)
    dual_system: DualSystemSection = Field(default_factory=DualSystemSection)
    nimbus_transformer: NimbusTransformerConfig = Field(default_factory=NimbusTransformerConfig)

    @model_validator(mode="after")
    def _validate_cross_choices(self) -> VLAModelConfig:
        vis_from_llm = self.vision.choice in ("from_llm", "none")
        proj_from_llm = self.projector.choice in ("from_llm", "none")
        if vis_from_llm and not proj_from_llm:
            raise NavikVLAConfigError(
                "model.projector.choice must be 'from_llm' (or 'none') when model.vision.choice is 'from_llm'"
            )
        if not vis_from_llm and proj_from_llm:
            raise NavikVLAConfigError(
                "model.projector.choice cannot be 'from_llm' or 'none' when a separate vision encoder is chosen"
            )

        if vis_from_llm:
            if self.lifter.choice != "none":
                raise NavikVLAConfigError(
                    "native VLM mode (model.vision.choice='from_llm') does not use 3D lifting; "
                    "set model.lifter.choice: none"
                )
            from hale_core.nn.llm.registry import get_llm_backbone_spec, is_registered

            from Navik_VLA.nn.models.llm_registry import register_hale_wam_llms

            register_hale_wam_llms()
            if not is_registered(self.llm.choice) or get_llm_backbone_spec(self.llm.choice).modality != "vision-language":
                raise NavikVLAConfigError(
                    f"model.vision.choice='from_llm' requires a registered native vision-language model "
                    f"(e.g. 'visionpsy2-490m', 'smolvlm2-256m', 'qwen3.5-0.8b'), got {self.llm.choice!r}"
                )

        if self.lifter.projector is not None:
            if self.lifter.projector.choice in ("from_llm", "none"):
                raise NavikVLAConfigError(
                    "model.lifter.projector.choice cannot be 'from_llm' or 'none' when a 3D lifter is configured"
                )
            if "choice" in self.projector.model_fields_set and self.projector.choice != self.lifter.projector.choice:
                raise NavikVLAConfigError(
                    f"conflicting projector choices: model.projector.choice={self.projector.choice!r} vs "
                    f"model.lifter.projector.choice={self.lifter.projector.choice!r}"
                )

        if self.consistency.choice != "none":
            if self.world_model.choice != "meanflow_dit":
                raise NavikVLAConfigError(
                    "model.consistency requires an active world model (model.world_model.choice: meanflow_dit)"
                )
            if "depth" not in self.world_model.targets:
                raise NavikVLAConfigError(
                    "model.consistency requires 'depth' in model.world_model.targets"
                )
        return self
