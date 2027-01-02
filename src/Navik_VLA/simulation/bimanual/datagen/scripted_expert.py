"""A hand-written controller: IK waypoints, smoothly interpolated."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.ik_solver import IKSolver


class ScriptedExpert:
    """Control targets over time for a bar starting ``start_offset`` from the stand's centre.

    Args:
        env: the environment the plan is made for.
        start_offset: the bar's y offset in this episode.

    Raises:
        ModelStateError: when a waypoint is out of the arm's reach.
    """

    #: tool distance from the bar centre while holding it, and while backed away
    HOLD_X, AWAY_X = 0.055, 0.17
    LIFT, MAX_IK_ERROR = 0.09, 0.01

    def __init__(self, env: BimanualEnv, start_offset: float, lift_height: float | None = None) -> None:
        scene = env.scene
        y0, yg = scene.start_y + start_offset, scene.goal_y
        lift = self.LIFT if lift_height is None else lift_height
        low, high = scene.bar_z, scene.bar_z + lift
        hold, away = self.HOLD_X, self.AWAY_X
        opened, closed = scene.gripper_open, scene.gripper_closed
        # (seconds, tool |x|, y, z, gripper): approach, grasp, lift, carry, lower, release, retreat
        waypoints = [
            (2.0, away, y0, low, opened), (2.0, hold, y0, low, opened), (1.0, hold, y0, low, closed),
            (2.0, hold, y0, high, closed), (2.0, hold, yg, high, closed),
            (2.0, hold, yg, low + 0.003, closed), (1.0, hold, yg, low + 0.003, opened),
            (1.5, away, yg, low + 0.003, opened),
        ]
        self.times, self.targets = self._plan(env, waypoints)

    def _plan(self, env: BimanualEnv, waypoints: list) -> tuple[list[float], list[np.ndarray]]:
        solver = IKSolver(env.model)
        scratch = mujoco.MjData(env.model)
        mujoco.mj_resetDataKeyframe(env.model, scratch, 0)
        arms = ((env.left, -1.0), (env.right, 1.0))
        previous = {arm.side: scratch.qpos[arm.qadr].copy() for arm, _ in arms}

        first = np.zeros(env.ACT_DIM)
        for arm, _ in arms:
            first[arm.ctrl] = previous[arm.side]
            first[arm.grip] = env.scene.gripper_open

        times, targets = [0.0], [first]
        for seconds, x, y, z, gripper in waypoints:
            target = np.zeros(env.ACT_DIM)
            for arm, sign in arms:
                point = np.array([sign * x, y, z])
                joints, error = solver.solve(scratch, arm, point, previous[arm.side])
                if error > self.MAX_IK_ERROR:
                    raise ModelStateError(f"{arm.side} arm cannot reach {point} (off by {error:.3f} m)")
                previous[arm.side] = joints
                target[arm.ctrl] = joints
                target[arm.grip] = gripper
            times.append(times[-1] + seconds)
            targets.append(target)
        return times, targets

    def control_at(self, t: float) -> np.ndarray:
        """Control targets ``[14]`` at ``t`` seconds, with a smooth start and stop per segment."""
        for t0, c0, t1, c1 in zip(self.times, self.targets, self.times[1:], self.targets[1:]):
            if t <= t1:
                s = np.clip((t - t0) / (t1 - t0), 0, 1)
                s = s * s * (3 - 2 * s)
                return (1 - s) * c0 + s * c1
        return self.targets[-1]
