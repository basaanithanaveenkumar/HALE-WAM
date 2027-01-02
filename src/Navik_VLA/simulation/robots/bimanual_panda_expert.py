"""Damped-least-squares Jacobian IK scripted expert for RoboEval BimanualPanda."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.simulation.robots.bimanual_panda_env import ARM_HOME_QPOS, BimanualPandaEnv


class BimanualPandaExpert:
    """Computes smooth 16-DoF IK waypoints for dual Franka Emika Panda ``lift_pot``."""

    #: Vertical offset (m) from the ``hand`` body origin down to the finger pad center.
    GRASP_Z_OFFSET: float = 0.103
    #: Radial offset (m) compensating for outward gravity sag so pads center on handles.
    HANDLE_Y_OFFSET: float = -0.024
    #: Extra vertical clearance (m) when approaching above the pot handles before descending.
    APPROACH_Z_CLEARANCE: float = 0.12
    #: Target lift height (m) above resting table handle height.
    LIFT_HEIGHT: float = 0.16
    #: Maximum allowed Cartesian IK position error (m) per arm waypoint.
    MAX_IK_ERROR: float = 0.015
    #: Gripper actuator values for Menagerie Panda (255 = open, 0 = closed).
    GRIPPER_OPEN: float = 255.0
    GRIPPER_CLOSED: float = 0.0
    #: Human-readable phase descriptions keyed by waypoint interval.
    PHASE_DESCRIPTIONS: tuple[str, ...] = (
        "Move both Franka Panda arms into pre-grasp positions above the kitchen pot handles.",
        "Lower both Panda grippers symmetrically around the left and right pot handles.",
        "Close both parallel-jaw Panda grippers firmly onto the pot handles.",
        "Lift the kitchen pot vertically off the table with both Panda arms.",
        "Hold the lifted kitchen pot steady above the table.",
    )

    def __init__(self, env: BimanualPandaEnv, lift_height: float | None = None) -> None:
        """Plan smooth 16-DoF joint-space waypoints for the current ``env`` object pose."""
        if env.task_family != "lift_pot":
            raise ValueError(
                f"BimanualPandaExpert currently supports 'lift_pot', got {env.task_family!r}"
            )
        self.lift_height = float(self.LIFT_HEIGHT if lift_height is None else lift_height)
        self.times, self.targets = self._plan(env)

    @staticmethod
    def _downward_rot() -> np.ndarray:
        """Return 3x3 rotation matrix with gripper pointing down and jaws closing along X."""
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def _solve_arm_ik(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        body_name: str,
        qpos_slice: slice,
        dof_slice: slice,
        ctrl_lo: np.ndarray,
        ctrl_hi: np.ndarray,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        seed_q: np.ndarray,
        iters: int = 120,
        damping: float = 1e-2,
    ) -> tuple[np.ndarray, float]:
        """Solve 6-DoF damped-least-squares IK for one 7-DoF Panda arm."""
        body_id = int(model.body(body_name).id)  # target hand body ID
        data.qpos[qpos_slice] = seed_q  # initialize from previous waypoint
        jacp = np.zeros((3, model.nv), dtype=np.float64)  # translational Jacobian
        jacr = np.zeros((3, model.nv), dtype=np.float64)  # rotational Jacobian
        q_cur = seed_q.copy()  # current 7-DoF arm joints

        for _ in range(iters):
            data.qpos[qpos_slice] = q_cur
            mujoco.mj_forward(model, data)  # refresh body poses
            pos_err = target_pos - data.xpos[body_id]  # [3] world position error
            cur_rot = data.xmat[body_id].reshape(3, 3)  # [3, 3] current rotation
            rot_err = 0.5 * (
                np.cross(cur_rot[:, 0], target_rot[:, 0])
                + np.cross(cur_rot[:, 1], target_rot[:, 1])
                + np.cross(cur_rot[:, 2], target_rot[:, 2])
            )  # [3] axis-angle orientation error
            if np.linalg.norm(pos_err) < 1e-3 and np.linalg.norm(rot_err) < 5e-3:
                break
            err = np.concatenate([pos_err, 0.5 * rot_err])  # [6] weighted task error
            mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
            j_arm = np.vstack([jacp[:, dof_slice], 0.5 * jacr[:, dof_slice]])  # [6, 7]
            jjt = j_arm @ j_arm.T + (damping**2) * np.eye(6, dtype=np.float64)  # [6, 6]
            dq = j_arm.T @ np.linalg.solve(jjt, err)  # [7] DLS step
            dq = np.clip(dq, -0.2, 0.2)  # bound per-iteration joint step
            q_cur = np.clip(q_cur + dq, ctrl_lo, ctrl_hi)  # respect joint limits

        data.qpos[qpos_slice] = q_cur
        mujoco.mj_forward(model, data)
        final_err = float(np.linalg.norm(target_pos - data.xpos[body_id]))
        return q_cur, final_err

    def _plan(self, env: BimanualPandaEnv) -> tuple[list[float], list[np.ndarray]]:
        """Build timed 16-DoF control waypoints from the live handle positions in ``env``."""
        model = env.model
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = env.data.qpos[:]  # match current object and arm state
        mujoco.mj_forward(model, scratch)

        left_handle = scratch.geom_xpos[int(model.geom("handle_left").id)].copy()
        right_handle = scratch.geom_xpos[int(model.geom("handle_right").id)].copy()
        down_rot = self._downward_rot()  # gripper z-axis points downward

        # (duration_s, z_extra_above_handle, gripper_ctrl, phase_label_idx)
        # Subdivide the vertical lift into small Cartesian steps so both arms rise in lockstep.
        lift_steps = 4
        phases = [
            (1.5, self.GRASP_Z_OFFSET + self.APPROACH_Z_CLEARANCE, self.GRIPPER_OPEN, 0),
            (1.2, self.GRASP_Z_OFFSET + 0.03, self.GRIPPER_OPEN, 1),
            (0.8, self.GRASP_Z_OFFSET, self.GRIPPER_OPEN, 1),
            (1.0, self.GRASP_Z_OFFSET, self.GRIPPER_CLOSED, 2),
        ]
        for step_i in range(1, lift_steps + 1):
            frac = step_i / lift_steps
            phases.append((0.6, self.GRASP_Z_OFFSET + frac * self.lift_height, self.GRIPPER_CLOSED, 3))
        phases.append((1.1, self.GRASP_Z_OFFSET + self.lift_height, self.GRIPPER_CLOSED, 4))
        self._phase_indices: list[int] = [p[3] for p in phases]

        q_left = np.asarray(env.data.qpos[0:7], dtype=np.float64).copy()
        q_right = np.asarray(env.data.qpos[9:16], dtype=np.float64).copy()
        first = np.array(
            [*ARM_HOME_QPOS[:7], self.GRIPPER_OPEN, *ARM_HOME_QPOS[:7], self.GRIPPER_OPEN],
            dtype=np.float64,
        )
        first[:7] = q_left
        first[8:15] = q_right

        times = [0.0]
        targets = [first]
        for duration, z_off, grip, _ in phases:
            left_target = left_handle + np.array([0.0, -self.HANDLE_Y_OFFSET, z_off], dtype=np.float64)
            right_target = right_handle + np.array([0.0, self.HANDLE_Y_OFFSET, z_off], dtype=np.float64)
            q_left, err_l = self._solve_arm_ik(
                model,
                scratch,
                "left/hand",
                slice(0, 7),
                slice(0, 7),
                env.ctrl_lo[0:7],
                env.ctrl_hi[0:7],
                left_target,
                down_rot,
                q_left,
            )
            if err_l > self.MAX_IK_ERROR:
                raise ModelStateError(
                    f"left Panda arm cannot reach {left_target.tolist()} (off by {err_l:.3f} m)"
                )
            q_right, err_r = self._solve_arm_ik(
                model,
                scratch,
                "right/hand",
                slice(9, 16),
                slice(9, 16),
                env.ctrl_lo[8:15],
                env.ctrl_hi[8:15],
                right_target,
                down_rot,
                q_right,
            )
            if err_r > self.MAX_IK_ERROR:
                raise ModelStateError(
                    f"right Panda arm cannot reach {right_target.tolist()} (off by {err_r:.3f} m)"
                )
            target = np.zeros(env.ACT_DIM, dtype=np.float64)
            target[0:7] = q_left
            target[7] = grip
            target[8:15] = q_right
            target[15] = grip
            times.append(times[-1] + duration)
            targets.append(target)
        return times, targets

    def control_at(self, elapsed_s: float) -> np.ndarray:
        """Return smoothly interpolated 16-DoF target controls at ``elapsed_s`` seconds."""
        for t0, c0, t1, c1 in zip(self.times, self.targets, self.times[1:], self.targets[1:]):
            if elapsed_s <= t1:
                s = float(np.clip((elapsed_s - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
                s = s * s * (3.0 - 2.0 * s)  # smoothstep easing
                return ((1.0 - s) * c0 + s * c1).astype(np.float64)
        return self.targets[-1].astype(np.float64).copy()

    def phase_description(self, elapsed_s: float) -> str:
        """Return the natural-language phase caption for ``elapsed_s`` seconds."""
        for idx in range(len(self.times) - 1):
            if elapsed_s <= self.times[idx + 1]:
                label_idx = self._phase_indices[min(idx, len(self._phase_indices) - 1)]
                return self.PHASE_DESCRIPTIONS[label_idx]
        return self.PHASE_DESCRIPTIONS[-1]
