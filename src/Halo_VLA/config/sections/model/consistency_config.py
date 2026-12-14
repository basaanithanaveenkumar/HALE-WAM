"""Depth-action consistency: the depth head and the action head must describe the same motion."""

from __future__ import annotations

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection


class ConsistencyConfig(VLASection):
    """See ``docs/depth_action_consistency.md``. Needs a dataset from ``hale-wam-sim-replay``
    (``geometry_teacher: sim``) and world-model targets that include depth."""

    ARGS = {
        "enabled": "consistency_enabled",
        "weight": "consistency_weight",
        "warmup_steps": "consistency_warmup_steps",
        "ramp_steps": "consistency_ramp_steps",
        "detach_depth": "consistency_detach_depth",
        "tolerance_cm": "consistency_tolerance_cm",
        "delta_cm": "consistency_delta_cm",
        "dynamic_threshold_cm": "consistency_dynamic_threshold_cm",
        "visibility_tolerance_cm": "consistency_visibility_tolerance_cm",
    }

    OVERRIDES = {
        "enabled": "depth_action_consistency_enabled",
    }

    enabled: bool = True
    weight: float = Field(1.0, ge=0)  # the term is in cm^2 (Huber), so 1 is already a strong pull
    warmup_steps: int = Field(2000, ge=0)  # weight 0 for this many training steps
    ramp_steps: int = Field(2000, ge=1)  # then rises linearly to `weight`
    detach_depth: bool = True  # True: only the action head learns from this term
    tolerance_cm: float = Field(
        1.5, ge=0
    )  # disagreement below this is free (commanded vs realized gap)
    delta_cm: float = Field(1.0, gt=0)  # Huber transition
    dynamic_threshold_cm: float = Field(
        3.0, gt=0
    )  # pixels/points further than this from the median are dropped
    visibility_tolerance_cm: float = Field(
        2.0, gt=0
    )  # static cameras: a point is seen when this close to the true depth
