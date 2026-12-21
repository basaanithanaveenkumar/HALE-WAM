"""Universal interface for MuJoCo manipulation tasks and its registry."""

from __future__ import annotations

from abc import ABC, abstractmethod

import mujoco
import numpy as np
from hale_core.registry import NamedRegistry

#: config name (``task.kind``) -> :class:`ManipulationTask` subclass
MANIPULATION_TASKS = NamedRegistry("manipulation task")


class ManipulationTask(ABC):
    """Contract shared by every RL/BC manipulation task across robots and scenes.

    Subclasses register themselves with ``@MANIPULATION_TASKS.register_module(name=...)``
    and implement observation/action sizing, physics stepping, scripted-expert control,
    and scalar physical progress so trainers, judges, and visualizers remain
    task-agnostic.
    """

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Width of the proprioceptive state vector returned by :meth:`state`."""

    @property
    @abstractmethod
    def act_dim(self) -> int:
        """Width of the normalized action vector accepted by :meth:`step`."""

    @property
    @abstractmethod
    def max_steps(self) -> int:
        """Maximum environment steps per episode."""

    @property
    @abstractmethod
    def success_threshold(self) -> float:
        """Minimum final :meth:`progress` value counted as episode success."""

    @property
    @abstractmethod
    def model(self) -> mujoco.MjModel:
        """Compiled MuJoCo model for rendering and kinematics."""

    @property
    @abstractmethod
    def data(self) -> mujoco.MjData:
        """Live MuJoCo simulation state."""

    @property
    def camera_names(self) -> list[str]:
        """Named MuJoCo cameras used when rendering 4-quadrant rollout comparisons."""
        return ["overhead_cam", "teleoperator_pov"]

    @abstractmethod
    def reset(self, seed: int) -> None:
        """Reset the task to a deterministic initial state for ``seed``."""

    @abstractmethod
    def step(self, action: np.ndarray) -> None:
        """Advance the simulator by one control step using ``action [act_dim]`` in ``[-1, 1]``."""

    @abstractmethod
    def state(self) -> np.ndarray:
        """Proprioceptive state ``[state_dim]`` float32 for the policy trunk."""

    @abstractmethod
    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        """RGB camera observation ``[H, W, 3]`` uint8 seen by the policy and judge."""

    @abstractmethod
    def new_renderer(self) -> mujoco.Renderer:
        """Create a MuJoCo renderer sized for this task's observation images."""

    @abstractmethod
    def progress(self) -> float:
        """Monotonic scalar task progress used for ground-truth scoring and fidelity probes."""

    def lift(self) -> float:
        """Backward-compatible alias for :meth:`progress`."""
        return self.progress()

    def is_success(self) -> bool:
        """Whether current :meth:`progress` meets :attr:`success_threshold`."""
        return self.progress() >= self.success_threshold

    def apply_gripper_offset(self, offset_xyz: tuple[float, float, float] | list[float]) -> None:
        """Optional visualization/eval perturbation applied after :meth:`reset`."""
        del offset_xyz

    @abstractmethod
    def prepare_expert(self, level: float | None = None) -> None:
        """Plan an expert trajectory for the current reset state (raises on unreachable goals)."""

    @abstractmethod
    def expert_action(self, step: int) -> np.ndarray:
        """Return the normalized expert action ``[act_dim]`` in ``[-1, 1]`` for ``step``."""

    def arm_state(self) -> np.ndarray:
        """End-effector / arm joint vector saved for 3D visualization playback."""
        return self.state()

    def expert_command(self) -> np.ndarray:
        """Commanded joint pose saved alongside :meth:`arm_state` for rollout films."""
        return self.arm_state()

    def hand_poses(self, arm_state: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """Map :meth:`arm_state` to ``[(label, xyz [3], opening), ...]`` for 3D hand-path plots."""
        del arm_state
        return []
