"""A few hundred steps of one algorithm on one task: everything must run and stay finite.

Used by each algorithm's smoke test. Gymnasium tasks always run; the ALOHA / G1 tasks need
MuJoCo 4 first on ``PYTHONPATH`` and the generator code (``HALE_SIM_ROOT``, default: the repo).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mujoco
import pytest

from Navik_VLA.rl.config import RLConfigReader
from Navik_VLA.rl.pipelines.mujoco_rl_trainer import Trainer
from Navik_VLA.simulation.mujoco import TaskCatalog

REPO = Path(__file__).parents[4]
DATA = Path(os.environ.get("HALE_SIM_ROOT", REPO)) / "outputs" / "data"
HALE_SIM_READY = int(mujoco.__version__.split(".")[0]) >= 4 and (DATA / "sim_code/code").exists()
HALE_SIM_TASKS = [
    "aloha/lift_to_stand_pos_y",
    "aloha/lift_to_stand_neg_y",
    "aloha/lift_hold_return",
    "aloha/lift_slide_along_bar",
    "aloha/stack_on_tall_stand",
    "aloha/push_bar_with_grippers",
    "aloha/handover_between_grippers",
    "g1/g1_lift_and_hold_box",
    "g1/g1_carry_box_to_side_table",
]


def all_tasks() -> list:
    """Every Gymnasium MuJoCo task and every ALOHA / G1 task, as pytest parameters."""
    skip = pytest.mark.skipif(not HALE_SIM_READY, reason="needs MuJoCo 4 and the generator code")
    return TaskCatalog.gymnasium_ids() + [pytest.param(t, marks=skip) for t in HALE_SIM_TASKS]


def run_smoke(config: str, task: str, output_dir: Path, algorithm: list[str]) -> list[dict]:
    """Train ``config`` briefly on ``task``; returns the logged records after checking them."""
    settings = [
        "train.total_steps=200",
        "train.eval_every_steps=200",
        "train.eval_episodes=1",
        "train.checkpoint_every_steps=1000000",
        "train.tensorboard=false",
        f"train.output_dir={output_dir}",
        "env.max_episode_steps=40",
        "env.num_envs=2",
        "network.policy_hidden=[16]",
        "network.value_hidden=[16]",
        f"env.hale_sim.sim_dir={DATA / 'sim_code/code'}",
        f"env.hale_sim.menagerie_dir={DATA / 'mujoco_menagerie'}",
        *algorithm,
    ]
    trainer = Trainer(RLConfigReader().read(REPO / config, settings, env=task))
    try:
        final = trainer.train()
    finally:
        trainer.close()
    records = [json.loads(line) for line in (output_dir / "metrics.jsonl").read_text().splitlines()]
    assert any(r["kind"] == "train" for r in records)
    for record in records:
        assert all(math.isfinite(v) for v in record.values() if isinstance(v, float)), record
    assert math.isfinite(final["mean_return"])
    return records
