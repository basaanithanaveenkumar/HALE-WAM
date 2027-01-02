"""Entry points of the rollout processes. ``multiprocessing`` needs module-level functions."""

from __future__ import annotations

import torch

from Navik_VLA.rl.rollout.episode import Episode
from Navik_VLA.rl.rollout.rollout_worker import RolloutWorker
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig

_worker: RolloutWorker | None = None


def start(scene: SceneConfig, env: EnvConfig) -> None:
    """Build this process's environment once."""
    global _worker
    torch.set_num_threads(1)  # one core per process
    _worker = RolloutWorker(BimanualEnv(scene, env))


def run(job: tuple) -> list[Episode]:
    """``job = (weights, seeds, explore)``."""
    return _worker.run(*job)
