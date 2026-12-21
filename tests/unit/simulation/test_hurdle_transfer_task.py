"""Unit tests for HurdleTransferTask, HurdleTransferExpert, and master config wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.config.task_config import TaskConfig
from Halo_VLA.simulation.tasks import MANIPULATION_TASKS, HurdleTransferTask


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


def test_master_configs_use_hurdle_transfer() -> None:
    mid_cfg = load_vla_config("configs/nimbus/midtrain.yaml")
    assert mid_cfg.data.sim_task == "multi_task"
    assert 1 <= mid_cfg.data.sim_num_tasks <= 100

    for rl_path in ("configs/nimbus/ppo.yaml", "configs/nimbus/grpo.yaml"):
        raw = yaml.safe_load(Path(rl_path).read_text())
        assert raw["task"]["kind"] == "hurdle_transfer"
        assert raw["task"]["max_steps"] in (100, 120)
