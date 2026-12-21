"""Visualization settings for VLM-rewarded RL evaluation rollouts."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel


class RlVizConfig(StrictModel):
    """Configures visualization-only perturbations for RL A/B evaluation rollouts."""

    #: Initial [dx, dy, dz] m Cartesian offset mirrored as (±dx, dy, dz) from neutral gripper pose.
    gripper_init_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
