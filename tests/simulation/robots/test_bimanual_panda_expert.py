"""Unit tests for BimanualPandaExpert."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv
from Navik_VLA.simulation.robots.bimanual_panda_expert import BimanualPandaExpert


def test_class_constants() -> None:
    """Verify documented class constants and phase descriptions."""
    assert BimanualPandaExpert.GRASP_Z_OFFSET == pytest.approx(0.103)
    assert BimanualPandaExpert.HANDLE_Y_OFFSET == pytest.approx(-0.024)
    assert BimanualPandaExpert.APPROACH_Z_CLEARANCE == pytest.approx(0.12)
    assert BimanualPandaExpert.LIFT_HEIGHT == pytest.approx(0.16)
    assert BimanualPandaExpert.MAX_IK_ERROR == pytest.approx(0.015)
    assert BimanualPandaExpert.GRIPPER_OPEN == pytest.approx(255.0)
    assert BimanualPandaExpert.GRIPPER_CLOSED == pytest.approx(0.0)

    descriptions = BimanualPandaExpert.PHASE_DESCRIPTIONS
    assert isinstance(descriptions, tuple)
    assert len(descriptions) == 5
    for desc in descriptions:
        assert isinstance(desc, str)
        assert len(desc.strip()) > 0
        lower = desc.lower()
        assert "panda" in lower or "pot" in lower


def test_downward_rot_is_proper_orthogonal_downward_frame() -> None:
    """Verify _downward_rot returns a valid SO(3) matrix with z-axis [0, 0, -1]."""
    rot = BimanualPandaExpert._downward_rot()
    assert isinstance(rot, np.ndarray)
    assert rot.shape == (3, 3)
    np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(rot[:, 2], np.array([0.0, 0.0, -1.0]), atol=1e-6)


def test_invalid_task_family_raises_value_error() -> None:
    """Verify non-lift_pot task families are rejected with ValueError."""
    fake_env = SimpleNamespace(task_family="unsupported_task")
    with pytest.raises(ValueError):
        BimanualPandaExpert(fake_env)  # type: ignore[arg-type]


def test_control_at_shape_dtype_bounds_and_clamping() -> None:
    """Verify control_at returns finite float64 (16,) within actuator bounds and clamps."""
    env = BimanualPandaEnv(task_family="lift_pot")
    try:
        env.reset(np.random.default_rng(0))
        expert = BimanualPandaExpert(env)

        ctrl_lo = env.model.actuator_ctrlrange[:, 0]
        ctrl_hi = env.model.actuator_ctrlrange[:, 1]

        for t in (-1.0, 0.0, 0.25, 1.0, 2.5, 5.0, 50.0, 500.0):
            ctrl = expert.control_at(t)
            assert isinstance(ctrl, np.ndarray)
            assert ctrl.shape == (16,)
            assert ctrl.dtype == np.float64
            assert np.all(np.isfinite(ctrl))
            assert np.all(ctrl >= ctrl_lo - 1e-6)
            assert np.all(ctrl <= ctrl_hi + 1e-6)

        # Clamps to final target for large elapsed_s.
        np.testing.assert_allclose(expert.control_at(50.0), expert.control_at(500.0), atol=1e-12)
    finally:
        if hasattr(env, "close"):
            env.close()


def test_phase_description_covers_all_phases() -> None:
    """Verify phase_description returns valid descriptions covering all 5 phases."""
    env = BimanualPandaEnv(task_family="lift_pot")
    try:
        env.reset(np.random.default_rng(0))
        expert = BimanualPandaExpert(env)

        seen: set[str] = set()
        for t in np.linspace(0.0, 10.0, 200):
            desc = expert.phase_description(float(t))
            assert desc in BimanualPandaExpert.PHASE_DESCRIPTIONS
            seen.add(desc)

        assert seen == set(BimanualPandaExpert.PHASE_DESCRIPTIONS)
        assert expert.phase_description(0.0) == BimanualPandaExpert.PHASE_DESCRIPTIONS[0]
        assert expert.phase_description(100.0) == BimanualPandaExpert.PHASE_DESCRIPTIONS[-1]
    finally:
        if hasattr(env, "close"):
            env.close()


def test_determinism_with_same_seed() -> None:
    """Verify identical reset seeds produce identical plans and control outputs."""
    env_a = BimanualPandaEnv(task_family="lift_pot")
    env_b = BimanualPandaEnv(task_family="lift_pot")
    try:
        env_a.reset(np.random.default_rng(0))
        env_b.reset(np.random.default_rng(0))
        expert_a = BimanualPandaExpert(env_a)
        expert_b = BimanualPandaExpert(env_b)

        for t in (0.0, 0.5, 1.5, 3.0, 5.0, 10.0):
            np.testing.assert_allclose(
                expert_a.control_at(t),
                expert_b.control_at(t),
                atol=1e-12,
            )

        if hasattr(expert_a, "times") and hasattr(expert_b, "times"):
            np.testing.assert_allclose(expert_a.times, expert_b.times, atol=1e-12)
        if hasattr(expert_a, "targets") and hasattr(expert_b, "targets"):
            np.testing.assert_allclose(expert_a.targets, expert_b.targets, atol=1e-12)
    finally:
        if hasattr(env_a, "close"):
            env_a.close()
        if hasattr(env_b, "close"):
            env_b.close()


def test_closed_loop_rollout_lifts_pot() -> None:
    """Verify closed-loop rollout achieves success on lift_pot with seed 0."""
    env = BimanualPandaEnv(
        task_family="lift_pot",
        max_steps=160,
        policy_dt=0.05,
        success_height=0.08,
    )
    try:
        env.reset(np.random.default_rng(0))
        expert = BimanualPandaExpert(env)

        for step in range(160):
            target = expert.control_at((step + 1) * env.policy_dt)
            action = np.clip((target - env.data.ctrl[:16]) / env.action_scale, -1.0, 1.0)
            env.step(action)

        assert env.progress() >= 0.08
        assert env.is_success()
    finally:
        if hasattr(env, "close"):
            env.close()
