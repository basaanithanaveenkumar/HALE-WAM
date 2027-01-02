"""Every task the backends offer, for smoke tests and the command line."""

from __future__ import annotations

import gymnasium as gym

from Navik_VLA.simulation.config.hale_sim_config import HaleSimConfig
from Navik_VLA.simulation.mujoco.registry import TASK_SCENES


class TaskCatalog:
    """Gymnasium's MuJoCo tasks (newest version of each) and the ALOHA / G1 tasks."""

    @staticmethod
    def gymnasium_ids() -> list[str]:
        """For example ``Ant-v5``, ``Hopper-v5`` ... sorted, one version per task."""
        newest: dict[str, gym.envs.registration.EnvSpec] = {}
        for spec in gym.registry.values():
            entry = spec.entry_point if isinstance(spec.entry_point, str) else ""
            if not entry.startswith("gymnasium.envs.mujoco"):
                continue
            current = newest.get(spec.name)
            if current is None or (spec.version or 0) > (current.version or 0):
                newest[spec.name] = spec
        return sorted(spec.id for spec in newest.values())

    @staticmethod
    def hale_sim_ids(config: HaleSimConfig | None = None) -> list[str]:
        """``<robot>/<task>`` for every robot; imports the generator code (needs MuJoCo 4)."""
        config = config or HaleSimConfig()
        return [
            f"{robot}/{task}"
            for robot in TASK_SCENES
            for task in TASK_SCENES.get(robot).task_names(config.sim_dir, config.menagerie_dir)
        ]
