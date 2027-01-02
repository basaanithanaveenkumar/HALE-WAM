"""Run one closed-loop episode and keep everything the videos need."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.evaluation.rollout.chunk_policy import ChunkPolicy
from Navik_VLA.evaluation.rollout.sim_backend import SimBackend
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.future_imaginer import FutureImaginer
from Navik_VLA.visualization.rollout.replan import Replan


class EpisodeRecorder:
    """The evaluator's control loop (same horizon, same replanning), with a memory."""

    def __init__(
        self,
        backend: SimBackend,
        policy: ChunkPolicy,
        *,
        execute_steps: int = 8,
        horizon_factor: float = 1.25,
    ) -> None:
        self.backend, self.policy = backend, policy
        self.execute_steps, self.horizon_factor = execute_steps, horizon_factor
        self._imaginer = FutureImaginer(policy)

    def record(
        self, task: str, seed: tuple[int, ...], *, imagine: bool = True
    ) -> EpisodeRecording | None:
        """The episode of ``seed``, or ``None`` if the scripted expert cannot solve that scene.

        The same ``seed`` always gives the same episode, with or without ``imagine``.
        """
        setup = self.backend.reset(task, seed)
        if setup is None:
            return None
        instruction, expert_length = setup
        torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))

        frames, positions, replans = [self.backend.frame()], [self._position()], []
        states, used = [self.backend.state()], self.execute_steps
        for step in range(int(expert_length * self.horizon_factor)):
            if used >= self.execute_steps:
                replans.append(self._look(step, frames, instruction, imagine))
                used = 0
            self.backend.step(replans[-1].chunk[used])
            used += 1
            frames.append(self.backend.frame())
            positions.append(self._position())
            states.append(self.backend.state())
        success = self.backend.success()
        return EpisodeRecording(
            task,
            instruction,
            success,
            frames,
            positions,
            states,
            replans,
            self.backend.expert_actions,
        )

    def _position(self) -> np.ndarray:
        return self.backend.physics[1].qpos.copy()

    def _look(self, step: int, frames: list, instruction: str, imagine: bool) -> Replan:
        state = self.backend.state()
        chunk = self.policy.act(frames, state, instruction)
        future, reply = [], ""
        if imagine:
            future, reply = self._imaginer.imagine(self.policy.batch(frames, state, instruction))
        history = [frames[i] for i in self.policy.history_indices(len(frames) - 1)]
        return Replan(step, history, future, reply, chunk)
