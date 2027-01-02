"""Unit tests for BimanualPandaScene (two Apache-2.0 Panda arms + RoboEval cameras)."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from Navik_VLA.simulation.robots.bimanual_panda_scene import (
    ARM_HOME_QPOS,
    LEFT_BASE_POS,
    RIGHT_BASE_POS,
    BimanualPandaScene,
)

ALL_FAMILIES = ("lift_pot", "lift_tray", "pack_box", "cube_handover", "rotate_valve")
EXPECTED_CAMERAS = ("head", "front", "external", "left/wrist", "right/wrist")
EXPECTED_ACTUATORS = 16


def _model_names(model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int) -> list[str]:
    """Extract named MuJoCo model entries for assertions."""
    return [
        mujoco.mj_id2name(model, obj_type, idx) or ""
        for idx in range(count)
    ]


class TestBimanualPandaScene:
    """Contract tests for composing the dual-Panda RoboEval MuJoCo scene."""

    def test_scene_constants(self) -> None:
        assert len(LEFT_BASE_POS) == 3
        assert len(RIGHT_BASE_POS) == 3
        assert len(ARM_HOME_QPOS) == 9
        assert set(BimanualPandaScene.CAMERA_SPECS.keys()) == {"head", "front", "external"}

    def test_missing_panda_xml_raises(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.xml"
        with pytest.raises(FileNotFoundError):
            scene = BimanualPandaScene(task_family="lift_pot", panda_xml=missing)
            scene.build_spec()

    @pytest.mark.parametrize("unknown", ["unknown_task", "", "Lift_Pot", "open_door"])
    def test_unknown_task_family_raises(self, unknown: str) -> None:
        with pytest.raises(ValueError):
            scene = BimanualPandaScene(task_family=unknown)
            scene.build_spec()

    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_compile_all_families_structure(self, family: str) -> None:
        scene = BimanualPandaScene(task_family=family)
        spec = scene.build_spec()
        assert isinstance(spec, mujoco.MjSpec)

        model, data = scene.compile()
        assert isinstance(model, mujoco.MjModel)
        assert isinstance(data, mujoco.MjData)
        assert model.nu == EXPECTED_ACTUATORS

        actuator_names = _model_names(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu)
        assert sum(name.startswith("left/") for name in actuator_names) == 8
        assert sum(name.startswith("right/") for name in actuator_names) == 8

        camera_names = set(_model_names(model, mujoco.mjtObj.mjOBJ_CAMERA, model.ncam))
        assert set(EXPECTED_CAMERAS).issubset(camera_names)

        # Ensure physics forward evaluation produces finite kinematics.
        mujoco.mj_forward(model, data)
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.xpos))
