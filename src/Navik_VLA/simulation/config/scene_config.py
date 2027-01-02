"""Geometry of the bar-and-two-stands scene."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel


class SceneConfig(StrictModel):
    """Where the stands and the bar are, in metres.

    The bar lies along x. It starts on the stand at ``y = start_y`` and must end on the stand at
    ``y = start_y + shift``.
    """

    model_path: str = "ext_pkgs/mujoco_menagerie/aloha/scene.xml"
    start_y: float = -0.06
    shift: float = 0.12
    bar_z: float = 0.12
    bar_half_size: tuple[float, float, float] = (0.08, 0.01, 0.01)
    bar_mass: float = 0.05
    stand_half_x: float = 0.02
    stand_half_y: float = 0.025
    gripper_open: float = 0.037
    gripper_closed: float = 0.002
    hurdle_height: float = 0.0
    hurdle_half_y: float = 0.012

    @property
    def goal_y(self) -> float:
        """y of the goal stand."""
        return self.start_y + self.shift
