"""The bar-moving task as a step/reset environment with a sparse reward."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.simulation.bimanual.arm import Arm
from Navik_VLA.simulation.bimanual.scene_builder import SceneBuilder
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig


class BimanualEnv:
    """Both arms move a bar from one stand to the other.

    The reward is 1 only when the bar rests on the goal stand and both grippers are open.

    Observation ``[33]``: 12 arm joints, 14 control targets, bar position, bar velocity, time.
    Action ``[14]`` in ``[-1, 1]``: change of the control targets.
    """

    OBS_DIM = 12 + 14 + 3 + 3 + 1
    ACT_DIM = 14

    def __init__(self, scene: SceneConfig, env: EnvConfig) -> None:
        self.scene = scene
        self.config = env
        self.model = SceneBuilder(scene).build()
        self.data = mujoco.MjData(self.model)
        self.left, self.right = Arm(self.model, "left"), Arm(self.model, "right")
        self.arm_qadr = self.left.qadr + self.right.qadr
        self.low, self.high = self.model.actuator_ctrlrange.T
        bar_joint = self.model.joint(self.model.body("bar").jntadr[0])
        self.bar_qadr = int(bar_joint.qposadr[0])
        self.bar_vadr = int(bar_joint.dofadr[0])
        self.substeps = int(round(env.policy_dt / self.model.opt.timestep))
        self.action_scale = np.array(([env.joint_step] * 6 + [env.gripper_step]) * 2)  # [14]
        self.t = 0
        self.start_offset = 0.0

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        """Put the arms in the neutral pose and the bar near the start stand's centre."""
        model, data = self.model, self.data
        mujoco.mj_resetDataKeyframe(model, data, 0)
        # 1. Random start position of the bar.
        self.start_offset = float(rng.uniform(-self.config.start_offset, self.config.start_offset))
        data.qpos[self.bar_qadr:self.bar_qadr + 7] = [
            0, self.scene.start_y + self.start_offset, self.scene.bar_z + 0.001, 1, 0, 0, 0,
        ]
        # 2. Hold the current arm pose with open grippers.
        for arm in (self.left, self.right):
            data.ctrl[arm.ctrl] = data.qpos[arm.qadr]
            data.ctrl[arm.grip] = self.scene.gripper_open
        # 3. Let everything come to rest.
        for _ in range(self.config.settle_steps):
            mujoco.mj_step(model, data)
        self.t = 0
        return self.observation()

    def apply_gripper_offset(self, offset_xyz: tuple[float, float, float] | list[float]) -> None:
        """Shift left/right gripper sites from current pose by ``(-dx, dy, dz)`` and ``(+dx, dy, dz)``."""
        dx, dy, dz = (float(offset_xyz[0]), float(offset_xyz[1]), float(offset_xyz[2]))
        if abs(dx) <= 1e-6 and abs(dy) <= 1e-6 and abs(dz) <= 1e-6:
            return
        from Navik_VLA.simulation.bimanual.ik_solver import IKSolver

        mujoco.mj_kinematics(self.model, self.data)
        solver = IKSolver(self.model)
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        for arm, sign in ((self.left, -1.0), (self.right, 1.0)):
            target = self.data.site_xpos[arm.site].copy() + np.array([sign * dx, dy, dz], dtype=np.float64)
            joints, _ = solver.solve(scratch, arm, target, self.data.qpos[arm.qadr])
            self.data.qpos[arm.qadr] = joints
            self.data.ctrl[arm.ctrl] = joints
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.t = 0

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool]:
        """Apply one action -> ``(observation, reward, terminated, truncated)``."""
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + action * self.action_scale, self.low, self.high)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        success = self.is_success()
        dropped = self.data.qpos[self.bar_qadr + 2] < 0.05
        return self.observation(), float(success), bool(success or dropped), self.t >= self.config.max_steps

    def observation(self) -> np.ndarray:
        """The current observation ``[33]``."""
        data = self.data
        return np.concatenate([
            data.qpos[self.arm_qadr],
            data.ctrl,
            data.qpos[self.bar_qadr:self.bar_qadr + 3],
            data.qvel[self.bar_vadr:self.bar_vadr + 3],
            [self.t / self.config.max_steps],
        ]).astype(np.float32)

    def is_success(self) -> bool:
        """Bar at rest on the goal stand, and both grippers released."""
        x, y, z = self.data.qpos[self.bar_qadr:self.bar_qadr + 3]
        speed = np.linalg.norm(self.data.qvel[self.bar_vadr:self.bar_vadr + 3])
        released = all(self.data.ctrl[arm.grip] > 0.03 for arm in (self.left, self.right))
        return bool(
            abs(y - self.scene.goal_y) < 0.012 and abs(x) < 0.02
            and z < self.scene.bar_z + 0.008 and speed < 0.02 and released
        )
