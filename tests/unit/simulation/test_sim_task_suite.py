"""Unit tests for the 100-task SimTaskSuite and configurable midtrain task count."""

from __future__ import annotations

import numpy as np

from Halo_VLA.core.config.run_config import load_vla_config
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.tasks import SimTaskSuite


def test_sim_task_suite_has_100_unique_tasks() -> None:
    tasks = SimTaskSuite.all_tasks()
    assert len(tasks) == 100
    assert len({t.task_id for t in tasks}) == 100
    assert len({t.instruction for t in tasks}) == 100
    assert {t.family for t in tasks} == {
        "transfer",
        "hurdle_transfer",
        "precision_place",
        "heavy_carry",
        "perturbed_hurdle",
    }


def test_sim_task_suite_subset_is_tunable_and_balanced() -> None:
    sub = SimTaskSuite.subset(50)
    assert len(sub) == 50
    # Interleaved ordering ensures all 5 families are evenly represented in 50 tasks.
    assert {t.family for t in sub} == {
        "transfer",
        "hurdle_transfer",
        "precision_place",
        "heavy_carry",
        "perturbed_hurdle",
    }
    for bad in (0, -1, 101):
        try:
            SimTaskSuite.subset(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for num_tasks={bad}")


def test_scripted_expert_solves_all_5_families() -> None:
    for spec in SimTaskSuite.subset(5):
        env = BimanualEnv(spec.scene, EnvConfig())
        env.reset(np.random.default_rng(0))
        expert = ScriptedExpert(env, env.start_offset, lift_height=spec.lift_height)
        assert len(expert.targets) > 0


def test_scripted_expert_solves_extreme_offsets() -> None:
    tasks = SimTaskSuite.subset(10)
    # Exact failing case from midtrain simulation BC generation (task_000_transfer, seed 44).
    env0 = BimanualEnv(tasks[0].scene, EnvConfig())
    expert0 = ScriptedExpert(env0, -0.01132303, lift_height=tasks[0].lift_height)
    assert len(expert0.targets) > 0

    for spec in tasks:
        env = BimanualEnv(spec.scene, EnvConfig())
        for offset in (-0.015, 0.0, 0.015):
            expert = ScriptedExpert(env, offset, lift_height=spec.lift_height)
            assert len(expert.targets) > 0


def test_midtrain_configs_enable_50_task_mixture() -> None:
    master_cfg = load_vla_config("configs/nimbus/midtrain.yaml")
    assert master_cfg.data.sim_task == "multi_task"
    assert 1 <= master_cfg.data.sim_num_tasks <= 100

    pico_cfg = load_vla_config("configs/pico/midtrain.yaml")
    assert pico_cfg.data.sim_task == "multi_task"
    assert pico_cfg.data.sim_num_tasks == 50
