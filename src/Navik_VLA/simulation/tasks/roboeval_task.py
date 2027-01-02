"""ManipulationTask wrapper exposing RoboEval BimanualPanda tasks to BC and PPO."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.robots.bimanual_panda_env import BimanualPandaEnv
from Navik_VLA.simulation.robots.bimanual_panda_expert import BimanualPandaExpert
from Navik_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS, ManipulationTask
from Navik_VLA.simulation.tasks.roboeval_task_suite import RoboEvalTaskSuite


class RoboEvalTask(ManipulationTask):
    """Adapts :class:`BimanualPandaEnv` to HALE-WAM's :class:`ManipulationTask` contract."""

    def __init__(self, scene: SceneConfig, env: EnvConfig, task: TaskConfig) -> None:
        if task.kind not in RoboEvalTaskSuite.SPECS:
            raise ValueError(
                f"unknown RoboEval task kind {task.kind!r}; choose from {sorted(RoboEvalTaskSuite.SPECS)}"
            )
        family = task.kind
        self.spec = RoboEvalTaskSuite.get_spec(family)
        self.config = task
        panda_xml = scene.model_path if "panda" in str(scene.model_path).lower() else None
        self.env = BimanualPandaEnv(
            task_family=family,
            max_steps=task.max_steps,
            policy_dt=env.policy_dt,
            success_height=task.success_height,
            panda_xml=panda_xml,
        )
        self._expert: BimanualPandaExpert | None = None

    @property
    def state_dim(self) -> int:
        """Width of the 33-D dual-Panda proprioceptive state vector."""
        return self.env.STATE_DIM

    @property
    def act_dim(self) -> int:
        """Width of the 16-DoF dual-Panda normalized action vector."""
        return self.env.ACT_DIM

    @property
    def max_steps(self) -> int:
        """Maximum environment steps per episode."""
        return self.config.max_steps

    @property
    def success_threshold(self) -> float:
        """Minimum vertical lift progress (m) counted as success."""
        return self.config.success_height

    @property
    def model(self) -> mujoco.MjModel:
        """Compiled MuJoCo model."""
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        """Live MuJoCo simulation data."""
        return self.env.data

    @property
    def camera_names(self) -> list[str]:
        """Ordered camera names so the first 3 are ``1 head + 2 wrist`` views."""
        return ["head", "left/wrist", "right/wrist", "front", "external"]

    def reset(self, seed: int) -> None:
        """Reset episode deterministically for ``seed``."""
        self.env.reset(np.random.default_rng(seed))

    def step(self, action: np.ndarray) -> None:
        """Advance simulation by one control step."""
        self.env.step(action)

    def state(self) -> np.ndarray:
        """Return 33-D proprioceptive state float32 array."""
        return self.env.state()

    def arm_state(self) -> np.ndarray:
        """Return 16-D joint+gripper proprioceptive state matching ``bimanual_panda`` slot."""
        return self.env.data.qpos[self.env._arm_qadr].astype(np.float32).copy()

    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        """Render primary ``head`` RGB uint8 camera observation."""
        return self.env.render(renderer, camera=self.camera_names[0])

    def new_renderer(self) -> mujoco.Renderer:
        """Create a MuJoCo renderer sized for this task's images."""
        size = self.config.image_size
        return mujoco.Renderer(self.env.model, size, size)

    def progress(self) -> float:
        """Return bounded vertical lift progress (m) above resting table pose."""
        return self.env.progress()

    def prepare_expert(self, level: float | None = None) -> None:
        """Plan the scripted IK expert trajectory for the current episode state."""
        del level
        if self.spec.task_family == "lift_pot":
            self._expert = BimanualPandaExpert(self.env)
        else:
            self._expert = None

    def expert_action(self, step: int) -> np.ndarray:
        """Return normalized 16-D delta action from ``BimanualPandaExpert`` for ``lift_pot``."""
        if self.spec.task_family == "lift_pot":
            if self._expert is None:
                self.prepare_expert()
            assert self._expert is not None
            elapsed = (step + 1) * self.env.policy_dt
            target = self._expert.control_at(elapsed)
            delta = (target - self.env.data.ctrl[: self.act_dim]) / self.env.action_scale
            return np.clip(delta, -1.0, 1.0).astype(np.float32)
        phase = min(1.0, step / max(1, self.max_steps // 2))
        act = np.zeros(self.act_dim, dtype=np.float32)
        act[1] = 0.25 * (1.0 - phase)
        act[9] = 0.25 * (1.0 - phase)
        act[7] = -0.3 if phase > 0.6 else 0.0
        act[15] = -0.3 if phase > 0.6 else 0.0
        return act


for _family in RoboEvalTaskSuite.SPECS:
    MANIPULATION_TASKS.register_module(name=_family)(RoboEvalTask)
