"""Damped least-squares inverse kinematics for one ALOHA arm."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.simulation.bimanual.arm import Arm


class IKSolver:
    """Finds joint angles that put the tool site at a point, pointing horizontally at the bar."""

    #: tool orientation per side: the left gripper points along +x, the right one along -x
    ORIENTATION = {"left": np.eye(3), "right": np.diag([-1.0, -1.0, 1.0])}

    def __init__(
        self,
        model: mujoco.MjModel,
        iterations: int = 200,
        damping: float = 1e-2,
        max_step: float = 0.25,
    ) -> None:
        self.model = model
        self.iterations = iterations
        self.damping = damping
        self.max_step = max_step

    def solve(
        self, data: mujoco.MjData, arm: Arm, target: np.ndarray, start: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """``target [3]``, ``start [6]`` -> joints ``[6]`` and the remaining position error (m).

        ``data`` is scratch space: its arm positions are overwritten.
        """
        model = self.model
        jac_pos, jac_rot = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        wanted = self.ORIENTATION[arm.side]
        q = start.copy()
        for _ in range(self.iterations):
            # 1. Where is the tool now?
            data.qpos[arm.qadr] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            have = data.site_xmat[arm.site].reshape(3, 3)
            # 2. Position error and orientation error (sum of the axis cross products).
            pos_err = target - data.site_xpos[arm.site]  # [3]
            rot_err = 0.5 * np.cross(have.T, wanted.T).sum(axis=0)  # [3]
            error = np.concatenate([pos_err, rot_err])  # [6]
            if np.linalg.norm(error) < 1e-4:
                break
            # 3. One damped Gauss-Newton step, kept inside the joint limits.
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, arm.site)
            jac = np.vstack([jac_pos[:, arm.vadr], jac_rot[:, arm.vadr]])  # [6, 6]
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping * np.eye(6), error)  # [6]
            step_norm = float(np.linalg.norm(step))
            if self.max_step > 0.0 and step_norm > self.max_step:
                step = step * (self.max_step / step_norm)
            q = np.clip(q + step, arm.limits[:, 0], arm.limits[:, 1])
        data.qpos[arm.qadr] = q
        mujoco.mj_kinematics(model, data)
        return q, float(np.linalg.norm(target - data.site_xpos[arm.site]))
