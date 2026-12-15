"""The task the policy is judged on."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class TaskConfig(StrictModel):
    """Instruction, episode length, success level and the camera the judge looks through."""

    kind: str = "lift"

    #: what the policy is told to do, and what the judge scores against
    instruction: str = (
        "Drive both left and right ALOHA grippers onto the opposite ends of the orange bar, "
        "close both grippers to grasp it cleanly, and lift the orange bar vertically above the central grey support post."
    )
    max_steps: int = Field(80, gt=0)
    #: a lift counts as success when the bar rose at least this far (metres)
    success_height: float = Field(0.06, gt=0)
    image_size: int = Field(448, gt=0)
    camera_lookat: tuple[float, float, float] = (0.0, 0.0, 0.18)
    camera_distance: float = Field(0.75, gt=0)
    camera_azimuth: float = 90.0
    camera_elevation: float = -8.0
