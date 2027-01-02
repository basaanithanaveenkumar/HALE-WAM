"""The bar-lifting task: the bimanual scene, a camera and the ground-truth height."""

from __future__ import annotations

import mujoco
import numpy as np

from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.tasks.lift_expert import LiftExpert
from Navik_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS, ManipulationTask


@MANIPULATION_TASKS.register_module(name="lift")
class LiftTask(ManipulationTask):
    """One episode of lifting the bar with both arms.

    There is no built-in reward: a :class:`RewardJudge` provides it. ``progress()``
    (aliased by ``lift()``) is the simulator's ground truth, used only to check the judge
    and the policy.

    State ``[27]``: 12 arm joints, 14 control targets, fraction of the episode elapsed. The
    bar's position is deliberately left out, so the policy has to see it.
    """

    STATE_DIM = 12 + 14 + 1
    ACT_DIM = BimanualEnv.ACT_DIM

    def __init__(self, scene: SceneConfig, env: EnvConfig, task: TaskConfig) -> None:
        self.config = task
        self.env = BimanualEnv(scene, env.model_copy(update={"max_steps": task.max_steps}))
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = task.camera_lookat
        self.camera.distance = task.camera_distance
        self.camera.azimuth = task.camera_azimuth
        self.camera.elevation = task.camera_elevation
        self._start_height = 0.0
        self._expert: ScriptedExpert | None = None
        self._hand_scratch = mujoco.MjData(self.env.model)
        self._hand_sites = [self.env.model.site(f"{s}/gripper").id for s in ("left", "right")]

    @property
    def state_dim(self) -> int:
        return self.STATE_DIM

    @property
    def act_dim(self) -> int:
        return self.ACT_DIM

    @property
    def max_steps(self) -> int:
        return self.config.max_steps

    @property
    def success_threshold(self) -> float:
        return self.config.success_height

    @property
    def model(self) -> mujoco.MjModel:
        return self.env.model

    @property
    def data(self) -> mujoco.MjData:
        return self.env.data

    @property
    def height(self) -> float:
        """Height of the bar's centre above the floor (m)."""
        return float(self.env.data.qpos[self.env.bar_qadr + 2])

    def progress(self) -> float:
        """How far the bar has risen since the start of the episode (m)."""
        return self.height - self._start_height

    def make_expert(self, demo_lift: float = 0.04) -> ScriptedExpert:
        """Return the scripted expert for generating BC and probe demonstrations."""
        return LiftExpert(self.env, self.env.start_offset, demo_lift)

    def prepare_expert(self, level: float | None = None) -> None:
        """Plan the scripted lift trajectory for the current reset state."""
        demo_lift = 0.04 if level is None else float(level)
        self._expert = self.make_expert(demo_lift)

    def expert_action(self, step: int) -> np.ndarray:
        """Normalized action ``[act_dim]`` in ``[-1, 1]`` from the prepared expert."""
        if self._expert is None:
            self.prepare_expert()
        target = self._expert.control_at((step + 1) * self.env.config.policy_dt)
        return np.clip((target - self.env.data.ctrl) / self.env.action_scale, -1.0, 1.0).astype(
            np.float32
        )

    def reset(self, seed: int) -> None:
        """Start the episode that ``seed`` describes."""
        self.env.reset(np.random.default_rng(seed))
        self._start_height = self.height
        self._expert = None

    def apply_gripper_offset(self, offset_xyz: tuple[float, float, float] | list[float]) -> None:
        """Perturb left/right initial gripper sites by ``(±dx, dy, dz)`` for eval/viz rollouts."""
        self.env.apply_gripper_offset(offset_xyz)
        self._start_height = self.height

    def state(self) -> np.ndarray:
        """The policy's proprioceptive input ``[27]``."""
        data = self.env.data
        elapsed = self.env.t / self.config.max_steps
        return np.concatenate([data.qpos[self.env.arm_qadr], data.ctrl, [elapsed]]).astype(np.float32)

    def step(self, action: np.ndarray) -> None:
        """Change the control targets by ``action [14]`` in ``[-1, 1]``."""
        self.env.step(action)

    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        """The judge's and policy's view ``[H, W, 3]`` uint8."""
        renderer.update_scene(self.env.data, self.camera)
        return renderer.render().copy()

    def new_renderer(self) -> mujoco.Renderer:
        """A renderer of the configured size; works for any task built from the same scene."""
        size = self.config.image_size
        return mujoco.Renderer(self.env.model, size, size)

    def arm_state(self) -> np.ndarray:
        """14-D left+right arm joint + gripper state for visualization."""
        data = self.env.data
        return np.concatenate(
            [
                data.qpos[self.env.left.qadr],
                [data.ctrl[self.env.left.grip]],
                data.qpos[self.env.right.qadr],
                [data.ctrl[self.env.right.grip]],
            ]
        ).astype(np.float32)

    def expert_command(self) -> np.ndarray:
        """14-D left+right joint target vector for visualization."""
        data = self.env.data
        return np.concatenate(
            [data.qpos[self.env.left.qadr], [0.0], data.qpos[self.env.right.qadr], [0.0]]
        ).astype(np.float32)

    def hand_poses(self, arm_state: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """Forward-kinematics gripper coordinates and normalized openings for ``HandPathView``."""
        self._hand_scratch.qpos[self.env.arm_qadr] = np.concatenate(
            [arm_state[:6], arm_state[7:13]]
        )
        mujoco.mj_kinematics(self.env.model, self._hand_scratch)
        poses = []
        for side, site_id, grip_idx in zip(("left", "right"), self._hand_sites, (6, 13)):
            closed, opened = self.env.model.actuator(f"{side}/gripper").ctrlrange
            opening = float(np.clip((arm_state[grip_idx] - closed) / (opened - closed), 0.0, 1.0))
            poses.append((side, self._hand_scratch.site_xpos[site_id].copy(), opening))
        return poses
