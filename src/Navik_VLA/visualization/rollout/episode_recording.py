"""One episode, kept so that videos can be drawn after it has finished."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Navik_VLA.visualization.rollout.replan import Replan


@dataclass(frozen=True)
class EpisodeRecording:
    """Args:
    task: task family name.
    instruction: the sentence given to the policy.
    success: the task's own success test at the end.
    frames: the policy camera, one per step.
    positions: every MuJoCo ``qpos``, one per step, to re-render from other cameras.
    states: the robot's joint values, one per step.
    replans: the policy calls, in order.
    expert: the scripted expert's commands ``[T, D]`` on the same scene (ground truth).
    """

    task: str
    instruction: str
    success: bool | None
    frames: list[np.ndarray]
    positions: list[np.ndarray]
    states: list[np.ndarray]
    replans: list[Replan]
    expert: np.ndarray

    def expert_chunk(self, step: int, length: int) -> np.ndarray:
        """The expert's ``length`` commands from ``step``; its last one is held after it ends."""
        indices = np.minimum(np.arange(step, step + length), len(self.expert) - 1)
        return self.expert[indices]

    def replan_at(self, step: int) -> Replan:
        """The policy call whose actions were being executed at ``step``."""
        return [r for r in self.replans if r.step <= step][-1]
