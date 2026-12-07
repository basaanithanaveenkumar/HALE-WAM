"""Entry points of the rollout processes. ``multiprocessing`` needs module-level functions."""

from __future__ import annotations

import torch

from Halo_VLA.rl.bimanual.config.env_config import EnvConfig
from Halo_VLA.rl.bimanual.config.scene_config import SceneConfig
from Halo_VLA.rl.bimanual.rollout.episode import Episode
from Halo_VLA.rl.bimanual.rollout.rollout_worker import RolloutWorker
from Halo_VLA.rl.bimanual.sim.bimanual_env import BimanualEnv

_worker: RolloutWorker | None = None


def start(scene: SceneConfig, env: EnvConfig) -> None:
    """Build this process's environment once."""
    global _worker
    torch.set_num_threads(1)  # one core per process
    _worker = RolloutWorker(BimanualEnv(scene, env))


def run(job: tuple) -> list[Episode]:
    """``job = (weights, seeds, explore)``."""
    return _worker.run(*job)
