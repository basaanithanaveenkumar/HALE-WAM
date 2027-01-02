"""Unit tests for HurdleTransferTask and barrier construction."""

from __future__ import annotations

import numpy as np

from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.tasks import MANIPULATION_TASKS, HurdleTransferTask


def test_hurdle_transfer_registered_and_builds_barrier() -> None:
    assert "hurdle_transfer" in MANIPULATION_TASKS
    task = MANIPULATION_TASKS.get("hurdle_transfer")(
        SceneConfig(), EnvConfig(), TaskConfig(kind="hurdle_transfer", max_steps=20)
    )
    assert isinstance(task, HurdleTransferTask)
    # Central hurdle_barrier geom must exist in compiled MuJoCo model.
    geom_id = task.model.geom("hurdle_barrier").id
    assert geom_id >= 0

    task.reset(0)
    for _ in range(10):
        task.step(np.zeros(task.act_dim, dtype=np.float32))
    assert task._perturbed is True
