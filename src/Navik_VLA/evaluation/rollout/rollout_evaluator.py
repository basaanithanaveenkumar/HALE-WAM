"""Run a policy in the simulator and count how often each task succeeds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from Navik_VLA.evaluation.rollout.chunk_policy import ChunkPolicy
from Navik_VLA.evaluation.rollout.sim_backend import SimBackend


class RolloutEvaluator:
    """Closed-loop evaluation.

    Args:
        backend: the robot's simulator.
        policy: predicts action chunks.
        execute_steps: how many actions of a chunk are executed before looking again.
        horizon_factor: episode length allowed, as a multiple of the expert's.
        output_dir: receives ``results.json`` and one GIF per task.
    """

    #: seed namespace for evaluation scenes; the data was generated with namespace 0
    SEED_NAMESPACE = 1000

    def __init__(
        self,
        backend: SimBackend,
        policy: ChunkPolicy,
        output_dir: str | Path,
        *,
        execute_steps: int = 8,
        horizon_factor: float = 1.25,
        visualize: bool = True,
    ) -> None:
        if execute_steps < 1:
            raise ValueError("execute_steps must be at least 1")
        self.backend, self.policy = backend, policy
        self.output_dir = Path(output_dir)
        self.execute_steps, self.horizon_factor = execute_steps, horizon_factor
        self.visualize = visualize

    def run_episode(self, instruction: str, horizon: int) -> tuple[bool, list[np.ndarray]]:
        """Drive the already-reset scene; returns ``(success, frames)``."""
        frames = [self.backend.frame()]
        chunk, used = None, 0
        for _ in range(horizon):
            if chunk is None or used >= min(self.execute_steps, len(chunk)):
                chunk, used = self.policy.act(frames, self.backend.state(), instruction), 0
            self.backend.step(chunk[used])
            used += 1
            frames.append(self.backend.frame())
        return self.backend.success(), frames

    def evaluate(self, episodes_per_task: int = 10) -> dict:
        """Success rate per task over unseen, expert-solvable scenes."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        for number, task in enumerate(self.backend.task_names):
            outcomes: list[bool] = []
            attempt = 0
            while len(outcomes) < episodes_per_task and attempt < 5 * episodes_per_task:
                setup = self.backend.reset(task, (self.SEED_NAMESPACE, number, attempt))
                attempt += 1
                if setup is None:
                    continue
                instruction, expert_length = setup
                success, frames = self.run_episode(
                    instruction, int(expert_length * self.horizon_factor)
                )
                if not outcomes:
                    self._save_gif(
                        frames, self.output_dir / f"{task}_{'success' if success else 'fail'}.gif"
                    )
                    if self.visualize:
                        self._save_model_view(task, (self.SEED_NAMESPACE, number, attempt - 1))
                outcomes.append(success)
                logger.info(
                    "{} episode {}: {}", task, len(outcomes), "success" if success else "fail"
                )
            results[task] = {"successes": int(sum(outcomes)), "episodes": len(outcomes)}
            self._write(results)  # after every task, so a stopped run keeps what it measured
        return results

    def _write(self, results: dict) -> None:
        (self.output_dir / "results.json").write_text(json.dumps(results, indent=1))

    def _save_gif(self, frames: list[np.ndarray], path: Path, every: int = 3) -> None:
        """Every ``every``-th frame, played at real speed."""
        pictures = [Image.fromarray(f) for f in frames[::every]]
        pictures[0].save(
            path,
            save_all=True,
            append_images=pictures[1:],
            duration=int(1000 * every / self.backend.fps),
            loop=0,
        )

    def _save_model_view(self, task: str, seed: tuple[int, ...]) -> None:
        """Render the default 2x2 ModelViewFilm 4-quadrant video when simulator physics exist."""
        if not (hasattr(self.backend, "physics") and hasattr(self.backend, "hands")):
            return
        try:
            from Navik_VLA.visualization.rollout import (
                EpisodeRecorder,
                HandPathView,
                ModelViewFilm,
                RunLabel,
            )
            from Navik_VLA.visualization.showcase.film_writer import FilmWriter

            episode = EpisodeRecorder(
                self.backend,
                self.policy,
                execute_steps=self.execute_steps,
                horizon_factor=self.horizon_factor,
            ).record(task, seed)
            if episode is None:
                return
            hand_view = HandPathView(episode, *self.backend.physics, self.backend.hands)
            try:
                film = ModelViewFilm(
                    episode,
                    hand_view,
                    RunLabel(getattr(self.backend, "display_name", "HALE-WAM")),
                )
                FilmWriter(gif_width=960, video=False).save(
                    film.frames(), self.output_dir / f"{task}_model_view"
                )
            finally:
                hand_view.close()
        except Exception:
            logger.exception("4-quadrant rollout visualization failed for {}", task)
