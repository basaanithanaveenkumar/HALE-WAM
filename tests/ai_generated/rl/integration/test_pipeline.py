"""The real simulation: the expert succeeds, and every stage runs from the command line."""

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "mujoco_menagerie" / "aloha" / "scene.xml"

pytest.importorskip("mujoco")
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="mujoco_menagerie/aloha not downloaded")

from Navik_VLA.cli.bimanual import main  # noqa: E402
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv  # noqa: E402
from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert  # noqa: E402
from Navik_VLA.simulation.config.env_config import EnvConfig  # noqa: E402
from Navik_VLA.simulation.config.scene_config import SceneConfig  # noqa: E402


@pytest.mark.parametrize("offset_seed", [0, 1, 2])
def test_scripted_expert_succeeds(offset_seed):
    env = BimanualEnv(SceneConfig(model_path=str(MODEL)), EnvConfig())
    assert env.reset(np.random.default_rng(offset_seed)).shape == (env.OBS_DIM,)
    expert = ScriptedExpert(env, env.start_offset)
    reward, done, truncated = 0.0, False, False
    while not (done or truncated):
        target = expert.control_at((env.t + 1) * env.config.policy_dt)
        _, reward, done, truncated = env.step((target - env.data.ctrl) / env.action_scale)
    assert reward == 1.0


def test_every_stage_runs(tmp_path):
    config = {
        "inherits": str(ROOT / "configs" / "rl" / "bimanual_smoke.yaml"),
        "scene": {"model_path": str(MODEL)},
        "datagen": {"path": str(tmp_path / "demos.npz")},
        "bc": {"checkpoint": str(tmp_path / "bc.pt")},
        "ppo": {"checkpoint": str(tmp_path / "rl.pt")},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    for command in (["demos"], ["bc"], ["eval", "--ckpt", str(tmp_path / "bc.pt")], ["rl"]):
        main([*command, "--config", str(path)])
    assert (tmp_path / "rl.pt").is_file()
