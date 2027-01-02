"""Adds the two stands and the bar to the MuJoCo Menagerie ALOHA scene."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.simulation.assets import MenagerieAssets
from Navik_VLA.simulation.config.scene_config import SceneConfig


class SceneBuilder:
    """Builds the compiled MuJoCo model of the task."""

    def __init__(self, config: SceneConfig) -> None:
        self.config = config

    def build(self) -> mujoco.MjModel:
        """Compile the scene.

        Raises:
            NavikVLAConfigError: when the ALOHA model is not at ``config.model_path``.
        """
        cfg = self.config
        path = MenagerieAssets.resolve(cfg.model_path)
        if not path.is_file():
            raise NavikVLAConfigError(
                f"ALOHA model not found at {path.resolve()}; see docs/bimanual_rl.md for the download"
            )
        spec = mujoco.MjSpec.from_file(str(path))
        half_x, half_y, half_z = cfg.bar_half_size

        # 1. Two fixed stands whose tops hold the bar centre at bar_z.
        top = cfg.bar_z - half_z
        for name, y in (("start_stand", cfg.start_y), ("goal_stand", cfg.goal_y)):
            spec.worldbody.add_geom(
                name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, y, top / 2],
                size=[cfg.stand_half_x, cfg.stand_half_y, top / 2], rgba=[0.4, 0.4, 0.45, 1],
            )
        if cfg.hurdle_height > 0.0:
            mid_y = 0.5 * (cfg.start_y + cfg.goal_y)
            spec.worldbody.add_geom(
                name="hurdle_barrier",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.0, mid_y, cfg.hurdle_height / 2.0],
                size=[cfg.stand_half_x * 2.5, cfg.hurdle_half_y, cfg.hurdle_height / 2.0],
                rgba=[0.25, 0.28, 0.35, 1.0],
            )

        # 2. The free bar. It is added last, so its 7 positions are at the end of qpos.
        start = [0.0, cfg.start_y, cfg.bar_z]
        bar = spec.worldbody.add_body(name="bar", pos=start)
        bar.add_freejoint()
        bar.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=list(cfg.bar_half_size), mass=cfg.bar_mass,
            rgba=[0.9, 0.35, 0.2, 1], condim=6, friction=[1.5, 0.01, 0.001],
        )

        # 3. The neutral keyframe has to cover the bar as well.
        key = spec.keys[0]
        key.qpos = np.concatenate([key.qpos, start, [1, 0, 0, 0]])
        return spec.compile()
