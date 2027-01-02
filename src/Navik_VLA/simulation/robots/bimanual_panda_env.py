"""16-DoF MuJoCo environment for RoboEval's BimanualPanda (two 7-DoF Pandas + grippers)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from Navik_VLA.simulation.robots.bimanual_panda_scene import ARM_HOME_QPOS, BimanualPandaScene

ACT_DIM = 16  # 7 arm joints + 1 parallel gripper per arm
STATE_DIM = 16 + 16 + 1  # qpos/ctrl proxy (16), actuator ctrl (16), normalized elapsed time (1)


class BimanualPandaEnv:
    """Headless MuJoCo environment for dual-arm Franka Emika Panda manipulation tasks."""

    ACT_DIM = ACT_DIM
    STATE_DIM = STATE_DIM

    def __init__(
        self,
        task_family: str = "lift_pot",
        action_mode: str = "delta",
        max_steps: int = 150,
        policy_dt: float = 0.05,
        success_height: float = 0.08,
        panda_xml: str | Path | None = None,
    ) -> None:
        if action_mode not in ("delta", "joint_position"):
            raise ValueError(f"unsupported action_mode {action_mode!r}; use 'delta' or 'joint_position'")
        self.task_family = task_family
        self.action_mode = action_mode
        self.max_steps = int(max_steps)
        self.policy_dt = float(policy_dt)
        self.success_height = float(success_height)
        self.scene = BimanualPandaScene(task_family=task_family, panda_xml=panda_xml)
        self.model, self.data = self.scene.compile()
        self.substeps = max(1, int(round(self.policy_dt / float(self.model.opt.timestep))))
        self.ctrl_lo = self.model.actuator_ctrlrange[:, 0].astype(np.float64).copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[:, 1].astype(np.float64).copy()
        # Menagerie Panda actuator8 uses ctrlrange [0, 255] (255=open 0.04m, 0=closed).
        self.action_scale = np.array(
            [0.08] * 7 + [25.0] + [0.08] * 7 + [25.0],
            dtype=np.float64,
        )
        self._obj_qadr = int(self.model.joint("task_object_free").qposadr[0])
        self._arm_qadr = self._resolve_qpos_indices()
        self._start_obj_z = 0.0
        self.t = 0

    def _resolve_qpos_indices(self) -> np.ndarray:
        """Map all 16 actuators (14 joint + 2 tendon-driven grippers) to exact qpos indices."""
        indices: list[int] = []
        for i in range(self.model.nu):
            if int(self.model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
                prefix = "left" if i < 8 else "right"
                indices.append(int(self.model.joint(f"{prefix}/finger_joint1").qposadr[0]))
            else:
                joint_id = int(self.model.actuator_trnid[i, 0])
                indices.append(int(self.model.joint(joint_id).qposadr[0]))
        return np.array(indices, dtype=np.int64)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Reset both Panda arms to home posture and jitter the task object deterministically."""
        rng = rng if rng is not None else np.random.default_rng(0)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:9] = np.asarray(ARM_HOME_QPOS, dtype=np.float64)
        self.data.qpos[9:18] = np.asarray(ARM_HOME_QPOS, dtype=np.float64)
        self.data.ctrl[:8] = np.array([*ARM_HOME_QPOS[:7], 255.0], dtype=np.float64)
        self.data.ctrl[8:16] = np.array([*ARM_HOME_QPOS[:7], 255.0], dtype=np.float64)
        dx = float(rng.uniform(-0.025, 0.025))
        dy = float(rng.uniform(-0.03, 0.03))
        self.data.qpos[self._obj_qadr : self._obj_qadr + 3] = np.array([0.42 + dx, dy, 0.82])
        for _ in range(150):
            mujoco.mj_step(self.model, self.data)
        self._start_obj_z = float(self.data.qpos[self._obj_qadr + 2])
        self.t = 0

    def step(self, action: np.ndarray) -> None:
        """Step the 16-DoF dual Panda rig by one policy step."""
        act = np.asarray(action, dtype=np.float64)
        if act.ndim != 1 or act.size != self.ACT_DIM:
            raise ValueError(f"expected 1-D action of shape ({self.ACT_DIM},), got {act.shape}")
        act = np.clip(act, -1.0, 1.0)
        if self.action_mode == "delta":
            target = self.data.ctrl[: self.ACT_DIM] + act * self.action_scale
        else:
            target = self.ctrl_lo + 0.5 * (act + 1.0) * (self.ctrl_hi - self.ctrl_lo)
        self.data.ctrl[: self.ACT_DIM] = np.clip(target, self.ctrl_lo, self.ctrl_hi)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1

    def state(self) -> np.ndarray:
        """Return 33-D proprioceptive state ``[joints(16), ctrl(16), elapsed(1)]``."""
        joints = self.data.qpos[self._arm_qadr]
        elapsed = np.array([self.t / max(1, self.max_steps)], dtype=np.float64)
        return np.concatenate([joints, self.data.ctrl[: self.ACT_DIM], elapsed]).astype(np.float32)

    def progress(self) -> float:
        """Return bounded task progress in metres (vertical lift above resting table pose)."""
        z = float(self.data.qpos[self._obj_qadr + 2])
        return max(0.0, z - self._start_obj_z)

    def is_success(self) -> bool:
        """True once task object lift meets ``self.success_height``."""
        return self.progress() >= self.success_height

    def render(self, renderer: mujoco.Renderer, camera: str = "head") -> np.ndarray:
        """Render RGB uint8 observation from any named RoboEval camera."""
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()
