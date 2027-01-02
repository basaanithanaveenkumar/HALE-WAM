"""Spreads episodes over worker processes."""

from __future__ import annotations

import multiprocessing as mp

import torch

from Navik_VLA.rl.rollout import worker_process
from Navik_VLA.rl.rollout.episode import Episode
from Navik_VLA.rl.rollout.rollout_worker import RolloutWorker
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig


class RolloutPool:
    """Collects episodes; use as a context manager so the processes are shut down.

    Args:
        scene, env: configs each worker builds its environment from.
        workers: number of processes; 1 runs in this process.
    """

    def __init__(self, scene: SceneConfig, env: EnvConfig, workers: int = 1) -> None:
        self.workers = workers
        if workers == 1:
            self._local, self._pool = RolloutWorker(BimanualEnv(scene, env)), None
        else:
            self._local = None
            # "spawn" is the safe start method on macOS with torch and MuJoCo.
            self._pool = mp.get_context("spawn").Pool(workers, worker_process.start, (scene, env))

    def collect(self, actor: torch.nn.Module, seeds: list[int], explore: bool) -> list[Episode]:
        """One episode per seed with the current weights of ``actor``."""
        weights = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        if self._pool is None:
            return self._local.run(weights, seeds, explore)
        jobs = [(weights, seeds[i::self.workers], explore) for i in range(self.workers)]
        results = self._pool.map(worker_process.run, [job for job in jobs if job[1]])
        return [episode for result in results for episode in result]

    def close(self) -> None:
        """Stop the worker processes."""
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
