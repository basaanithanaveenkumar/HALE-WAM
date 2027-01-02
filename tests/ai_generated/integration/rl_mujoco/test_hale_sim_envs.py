"""Every ALOHA and G1 task builds, resets and steps (needs MuJoCo 4 and the generator code)."""

import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
#: folder holding outputs/data (git-ignored, so a worktree may point at the main checkout)
REPO = Path(os.environ.get("HALE_SIM_ROOT", Path(__file__).parents[4]))
SIM = REPO / "outputs" / "data" / "sim_code" / "code"
pytestmark = pytest.mark.skipif(
    int(mujoco.__version__.split(".")[0]) < 4 or not SIM.exists(),
    reason="needs outputs/data/sim_code (generator code) and MuJoCo 4 first on PYTHONPATH",
)


def configs():
    from Navik_VLA.rl.config import EnvConfig, HaleSimConfig
    from Navik_VLA.simulation.mujoco import TaskCatalog

    sim = HaleSimConfig(sim_dir=str(SIM), menagerie_dir=str(REPO / "outputs/data/mujoco_menagerie"))
    return [
        EnvConfig(backend="hale_sim", id=task, hale_sim=sim)
        for task in TaskCatalog.hale_sim_ids(sim)
    ]


def test_every_task_resets_the_same_way_and_steps():
    from Navik_VLA.simulation.mujoco import HaleSimEnvBuilder

    tasks = configs()
    assert len(tasks) == 9
    for config in tasks:
        env = HaleSimEnvBuilder(config).build()
        first, _ = env.reset(seed=3)
        again, _ = env.reset(seed=3)
        np.testing.assert_array_equal(first, again)
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert observation.shape == env.observation_space.shape and np.isfinite(reward)
        assert {"is_success", "reach", "goal", "lift"} <= set(info)
        env.close()
