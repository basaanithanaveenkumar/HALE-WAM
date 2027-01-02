"""``model.consistency``: depth-action alignment (``depth_action`` or ``none``)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection

_ACTIVE_FIELDS: frozenset[str] = frozenset({
    "weight",
    "warmup_steps",
    "ramp_steps",
    "detach_depth",
    "tolerance_cm",
    "delta_cm",
    "dynamic_threshold_cm",
    "visibility_tolerance_cm",
})


class ConsistencyConfig(VLASection):
    """Geometric alignment between predicted future depth and predicted action trajectories."""

    ARGS = {
        "weight": "consistency_weight",
        "warmup_steps": "consistency_warmup_steps",
        "ramp_steps": "consistency_ramp_steps",
        "detach_depth": "consistency_detach_depth",
        "tolerance_cm": "consistency_tolerance_cm",
        "delta_cm": "consistency_delta_cm",
        "dynamic_threshold_cm": "consistency_dynamic_threshold_cm",
        "visibility_tolerance_cm": "consistency_visibility_tolerance_cm",
    }

    #: consistency choice: depth_action (requires world_model.targets with depth) | none
    choice: Literal["depth_action", "none"] = "none"
    #: loss weight in cm^2 Huber residual
    weight: float = Field(1.0, ge=0)
    #: steps at zero weight before ramping linearly to weight
    warmup_steps: int = Field(2000, ge=0)
    ramp_steps: int = Field(2000, ge=1)
    #: true stops consistency gradients from moving the depth head (trains action head only)
    detach_depth: bool = True
    #: free disagreement band and Huber transition in cm
    tolerance_cm: float = Field(1.5, ge=0)
    delta_cm: float = Field(1.0, gt=0)
    #: drop points shifting more than dynamic_threshold_cm vs median; static visibility gate
    dynamic_threshold_cm: float = Field(3.0, gt=0)
    visibility_tolerance_cm: float = Field(2.0, gt=0)

    @model_validator(mode="after")
    def _validate_choice(self) -> ConsistencyConfig:
        allowed = set() if self.choice == "none" else _ACTIVE_FIELDS
        self._require_allowed_fields("model.consistency", self.choice, allowed)
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        if "choice" in self.model_fields_set:
            out["consistency_enabled"] = self.choice == "depth_action"
        return out

    def model_overrides(self) -> dict[str, Any]:
        out = super().model_overrides()
        if "choice" in self.model_fields_set:
            out["depth_action_consistency_enabled"] = self.choice == "depth_action"
        return out
