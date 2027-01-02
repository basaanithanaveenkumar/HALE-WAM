"""Unit tests for the RoboEvalTask ManipulationTask wrapper."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.tasks.manipulation_task import (
    MANIPULATION_TASKS,
    ManipulationTask,
)
from Navik_VLA.simulation.tasks.roboeval_task import RoboEvalTask
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite

EXPECTED_FAMILIES = (
    "lift_pot",
    "lift_tray",
    "pack_box",
    "cube_handover",
    "rotate_valve",
)
EXPECTED_CAMERAS = ("head", "front", "external", "left/wrist", "right/wrist")


def _build_task(family: str) -> RoboEvalTask:
    """Instantiate RoboEvalTask for a specific RoboEval task family."""
    return RoboEvalTask(SceneConfig(), EnvConfig(), TaskConfig(kind=family))


class TestRoboEvalTaskRegistration:
    """Registry and inheritance contract for RoboEvalTask."""

    def test_is_manipulation_task_subclass(self) -> None:
        assert issubclass(RoboEvalTask, ManipulationTask)

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_registered_in_manipulation_tasks(self, family: str) -> None:
        assert family in RoboEvalTaskSuite.SPECS
        registered = MANIPULATION_TASKS.get(family)
        assert registered is RoboEvalTask

    def test_unknown_task_kind_raises(self) -> None:
        with pytest.raises(ValueError):
            _build_task("unknown_task")


class TestRoboEvalTaskContract:
    """Behavioral tests for RoboEvalTask runtime properties and methods."""

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_properties_and_cameras(self, family: str) -> None:
        task = _build_task(family)

        assert task.state_dim == 33
        assert task.act_dim == 16
        assert task.max_steps > 0
        assert task.success_threshold > 0.0
        assert isinstance(task.model, mujoco.MjModel)
        assert isinstance(task.data, mujoco.MjData)

        cams = task.camera_names
        assert isinstance(cams, list)
        assert len(cams) == 5
        assert cams[:3] == ["head", "left/wrist", "right/wrist"]
        assert set(EXPECTED_CAMERAS).issubset(set(cams))

    @pytest.mark.parametrize("family", EXPECTED_FAMILIES)
    def test_reset_determinism_and_state_shape(self, family: str) -> None:
        task_a = _build_task(family)
        task_b = _build_task(family)

        task_a.reset(seed=17)
        task_b.reset(seed=17)

        state_a = task_a.state()
        state_b = task_b.state()

        assert isinstance(state_a, np.ndarray)
        assert state_a.dtype == np.float32
        assert state_a.shape == (33,)
        assert np.all(np.isfinite(state_a))
        np.testing.assert_array_equal(state_a, state_b)

        prog_a = task_a.progress()
        prog_b = task_b.progress()
        assert isinstance(prog_a, float)
        assert prog_a >= 0.0
        np.testing.assert_allclose(prog_a, prog_b, atol=0.0)

    def test_step_contract_and_invalid_action(self) -> None:
        task = _build_task("lift_pot")
        task.reset(seed=0)

        with pytest.raises(ValueError):
            task.step(np.zeros(8, dtype=np.float32))

        action = np.zeros(task.act_dim, dtype=np.float32)
        task.step(action)

        state = task.state()
        assert state.dtype == np.float32
        assert state.shape == (33,)
        assert np.all(np.isfinite(state))
        assert task.progress() >= 0.0

    def test_expert_action_contract(self) -> None:
        task = _build_task("lift_pot")
        task.reset(seed=3)
        task.prepare_expert()
        task.prepare_expert(level=0.5)

        for step_idx in (0, 5, 25, 100):
            act = task.expert_action(step_idx)
            assert isinstance(act, np.ndarray)
            assert act.dtype == np.float32
            assert act.shape == (16,)
            assert np.all(np.isfinite(act))
            assert np.all(act >= -1.0)
            assert np.all(act <= 1.0)

            task.step(act)

        assert task.progress() >= 0.0

    @pytest.mark.render
    def test_new_renderer_and_render(self) -> None:
        task = _build_task("lift_pot")
        task.reset(seed=0)

        try:
            renderer = task.new_renderer()
        except Exception as exc:
            pytest.skip(f"Headless MuJoCo renderer unavailable: {exc}")

        try:
            frame = task.render(renderer)
        finally:
            renderer.close()

        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.uint8
        assert frame.ndim == 3
        assert frame.shape[2] == 3
