"""Unit tests for BimanualPandaEnv (16-DoF dual Franka Emika Panda env)."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from Navik_VLA.simulation.robots.bimanual_panda_env import (
    ACT_DIM,
    STATE_DIM,
    BimanualPandaEnv,
)

ALL_FAMILIES = ("lift_pot", "lift_tray", "pack_box", "cube_handover", "rotate_valve")
EXPECTED_CAMERAS = ("head", "front", "external", "left/wrist", "right/wrist")


def _joint_qpos_adr(model: mujoco.MjModel, joint_name: str) -> int:
    """Return the qpos index for a named MuJoCo joint."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    assert jid >= 0, f"Missing joint: {joint_name}"
    return int(model.jnt_qposadr[jid])


class TestBimanualPandaEnv:
    """Contract tests for the 16-DoF headless BimanualPandaEnv."""

    def test_dimension_constants(self) -> None:
        assert ACT_DIM == 16
        assert STATE_DIM == 33
        assert BimanualPandaEnv.ACT_DIM == 16
        assert BimanualPandaEnv.STATE_DIM == 33

    @pytest.mark.parametrize("bad_mode", ["velocity", "torque", "", "DELTA"])
    def test_invalid_action_mode_raises(self, bad_mode: str) -> None:
        with pytest.raises(ValueError):
            BimanualPandaEnv(task_family="lift_pot", action_mode=bad_mode)

    def test_missing_panda_xml_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            BimanualPandaEnv(task_family="lift_pot", panda_xml=tmp_path / "missing.xml")

    def test_reset_is_deterministic(self) -> None:
        env_a = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env_b = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env_a.reset(np.random.default_rng(123))
        env_b.reset(np.random.default_rng(123))

        np.testing.assert_array_equal(env_a.state(), env_b.state())
        np.testing.assert_allclose(env_a.progress(), env_b.progress(), atol=0.0)
        assert env_a.t == 0 and env_b.t == 0

    def test_state_contract_and_finger_joint_indices(self) -> None:
        env = BimanualPandaEnv(task_family="lift_pot", action_mode="delta", max_steps=100)
        env.reset(np.random.default_rng(7))
        left_adr = _joint_qpos_adr(env.model, "left/finger_joint1")
        right_adr = _joint_qpos_adr(env.model, "right/finger_joint1")

        s0 = env.state()
        assert isinstance(s0, np.ndarray) and s0.dtype == np.float32
        assert s0.shape == (STATE_DIM,) and np.all(np.isfinite(s0))
        np.testing.assert_allclose(s0[7], env.data.qpos[left_adr], atol=1e-6)
        np.testing.assert_allclose(s0[15], env.data.qpos[right_adr], atol=1e-6)
        assert isinstance(env.progress(), float) and env.progress() >= 0.0
        assert isinstance(env.is_success(), bool)

    def test_delta_mode_closes_both_grippers(self) -> None:
        env = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env.reset(np.random.default_rng(11))
        left_adr = _joint_qpos_adr(env.model, "left/finger_joint1")
        right_adr = _joint_qpos_adr(env.model, "right/finger_joint1")

        close_action = np.zeros(ACT_DIM, dtype=np.float32)
        close_action[7] = -1.0
        close_action[15] = -1.0
        for _ in range(15):
            env.step(close_action)

        s = env.state()
        assert env.data.qpos[left_adr] < 0.01
        assert env.data.qpos[right_adr] < 0.01
        np.testing.assert_allclose(s[7], env.data.qpos[left_adr], atol=1e-6)
        np.testing.assert_allclose(s[15], env.data.qpos[right_adr], atol=1e-6)

    def test_static_equilibrium_zero_action_drift(self) -> None:
        env = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env.reset(np.random.default_rng(21))
        free_jids = [
            jid for jid in range(env.model.njnt)
            if env.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
        ]
        assert len(free_jids) >= 1
        z_adrs = [int(env.model.jnt_qposadr[jid]) + 2 for jid in free_jids]
        z_init = [float(env.data.qpos[adr]) for adr in z_adrs]

        zero_action = np.zeros(ACT_DIM, dtype=np.float32)
        for _ in range(50):
            env.step(zero_action)

        for adr, z0 in zip(z_adrs, z_init):
            assert abs(float(env.data.qpos[adr]) - z0) < 0.002

    @pytest.mark.parametrize("bad_shape", [(0,), (8,), (15,), (17,), (2, 8), (1, 16)])
    def test_step_invalid_action_length_raises(self, bad_shape: tuple[int, ...]) -> None:
        env = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env.reset(np.random.default_rng(0))
        with pytest.raises(ValueError):
            env.step(np.zeros(bad_shape, dtype=np.float32))

    @pytest.mark.parametrize("action_mode", ["delta", "joint_position"])
    def test_step_clips_actions_bounds_ctrl_and_increments_t(self, action_mode: str) -> None:
        env_clipped = BimanualPandaEnv(task_family="lift_pot", action_mode=action_mode)
        env_extreme = BimanualPandaEnv(task_family="lift_pot", action_mode=action_mode)
        env_clipped.reset(np.random.default_rng(42))
        env_extreme.reset(np.random.default_rng(42))

        raw_action = np.linspace(-5.0, 5.0, ACT_DIM, dtype=np.float32)
        env_clipped.step(np.clip(raw_action, -1.0, 1.0))
        env_extreme.step(raw_action)

        assert env_clipped.t == 1 and env_extreme.t == 1
        np.testing.assert_allclose(env_extreme.data.ctrl, env_clipped.data.ctrl, atol=1e-6)
        np.testing.assert_allclose(env_extreme.state(), env_clipped.state(), atol=1e-6)
        assert np.all(env_extreme.data.ctrl >= env_extreme.ctrl_lo - 1e-6)
        assert np.all(env_extreme.data.ctrl <= env_extreme.ctrl_hi + 1e-6)

    def test_multi_step_determinism_and_elapsed_increases(self) -> None:
        env_a = BimanualPandaEnv(task_family="cube_handover", action_mode="delta", max_steps=50)
        env_b = BimanualPandaEnv(task_family="cube_handover", action_mode="delta", max_steps=50)
        env_a.reset(np.random.default_rng(99))
        env_b.reset(np.random.default_rng(99))
        elapsed_start = float(env_a.state()[-1])

        rng_a, rng_b = np.random.default_rng(321), np.random.default_rng(321)
        for step_idx in range(1, 6):
            env_a.step(rng_a.uniform(-0.5, 0.5, size=ACT_DIM).astype(np.float32))
            env_b.step(rng_b.uniform(-0.5, 0.5, size=ACT_DIM).astype(np.float32))
            assert env_a.t == step_idx
            np.testing.assert_allclose(env_a.state(), env_b.state(), atol=1e-6)
        assert float(env_a.state()[-1]) > elapsed_start

    @pytest.mark.parametrize("family", ALL_FAMILIES)
    def test_env_runs_all_families(self, family: str) -> None:
        env = BimanualPandaEnv(task_family=family, action_mode="delta")
        env.reset(np.random.default_rng(5))
        env.step(np.zeros(ACT_DIM, dtype=np.float32))
        assert env.t == 1 and env.state().shape == (STATE_DIM,)
        assert env.state().dtype == np.float32 and env.progress() >= 0.0

    @pytest.mark.render
    @pytest.mark.parametrize("camera", EXPECTED_CAMERAS)
    def test_render_named_cameras(self, camera: str) -> None:
        env = BimanualPandaEnv(task_family="lift_pot", action_mode="delta")
        env.reset(np.random.default_rng(0))
        try:
            renderer = mujoco.Renderer(env.model, height=64, width=64)
        except Exception as exc:
            pytest.skip(f"Headless MuJoCo renderer unavailable: {exc}")
        try:
            frame = env.render(renderer, camera=camera)
        finally:
            renderer.close()
        assert isinstance(frame, np.ndarray) and frame.dtype == np.uint8
        assert frame.shape == (64, 64, 3)
