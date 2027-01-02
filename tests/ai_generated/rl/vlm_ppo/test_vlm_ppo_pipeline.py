"""Real MuJoCo, tiny model: pretrain -> probe -> PPO -> pictures.

The vision-language model is replaced by a fake one, so this runs offline. Set
``HALE_VLM_SMOKE=1`` to also run it with the real model named in the config.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from hale_core.config import load_registered_config

ROOT = Path(__file__).resolve().parents[4]
MODEL = ROOT / "ext_pkgs" / "mujoco_menagerie" / "aloha" / "scene.xml"

pytest.importorskip("mujoco")
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="ALOHA model submodule not checked out")

from Navik_VLA.rl.pipelines.vlm_ppo_pipeline import VlmPpoPipeline  # noqa: E402
from Navik_VLA.rl.vlm_reward import VlmRatingJudge  # noqa: E402
from Navik_VLA.rl.vlm_reward.judged_rollout_pool import JudgedRolloutPool  # noqa: E402
from Navik_VLA.simulation.tasks.lift_expert import LiftExpert  # noqa: E402


def tiny_config(tmp_path, judge="vlm_rating"):
    config = load_registered_config(ROOT / "configs" / "rl" / "vlm_ppo_smoke.yaml", "vlm_ppo")
    config.device = "cpu"
    config.output_dir = str(tmp_path)
    config.scene.model_path = str(MODEL)
    config.task.max_steps, config.task.image_size = 12, 64
    config.trunk.img_size, config.trunk.emb_dim = 32, 64
    config.trunk.num_layers, config.trunk.num_heads = 1, 4
    config.pretrain.checkpoint = str(tmp_path / "bc.pt")
    config.ppo.checkpoint = str(tmp_path / "ppo.pt")
    config.judge.name = judge
    return config


def test_expert_really_lifts_the_bar(tmp_path, tokenizer):
    config = tiny_config(tmp_path)
    config.task.max_steps = 80
    task = VlmPpoPipeline(config, tokenizer=tokenizer).new_task()
    task.reset(0)
    env = task.env
    expert = LiftExpert(env, env.start_offset, 0.15)
    for step in range(80):
        target = expert.control_at((step + 1) * env.config.policy_dt)
        task.step((target - env.data.ctrl) / env.action_scale)
    assert task.lift() > 0.1


def test_judge_scores_become_block_rewards(tmp_path, tokenizer, fake_vlm):
    pipeline = VlmPpoPipeline(
        tiny_config(tmp_path), judge=VlmRatingJudge(fake_vlm, "q"), tokenizer=tokenizer
    )
    trunk, actor = pipeline.new_policy()
    pool = JudgedRolloutPool(pipeline.new_task, trunk.eval(), pipeline.judge, 5, "cpu")
    first, second = pool.collect(actor, [0, 1], explore=True)
    pool.close()
    assert first.obs.shape == (12, trunk.feature_dim) and first.act.shape == (12, 14)
    assert first.score_steps.tolist() == [4, 9, 11]  # every 5 steps, and the last step
    np.testing.assert_allclose(first.reward, np.repeat(first.scores, [5, 5, 2]))
    assert not np.array_equal(first.act, second.act)  # each seed has its own noise


def test_every_stage_runs(tmp_path, tokenizer, fake_vlm):
    pipeline = VlmPpoPipeline(
        tiny_config(tmp_path), judge=VlmRatingJudge(fake_vlm, "q"), tokenizer=tokenizer
    )
    pipeline.pretrain()
    pipeline.probe()
    before, after = pipeline.train()
    assert before.episodes == after.episodes == 2
    assert len(json.loads((tmp_path / "results.json").read_text())["history"]) == 2
    assert (tmp_path / "ppo.pt").is_file() and (tmp_path / "after.npz").is_file()


@pytest.mark.skipif(not os.environ.get("HALE_VLM_SMOKE"), reason="set HALE_VLM_SMOKE=1")
def test_real_vlm_scores_are_probabilities(tmp_path):
    pipeline = VlmPpoPipeline(tiny_config(tmp_path))
    scores = pipeline.judge.score([np.zeros((64, 64, 3), np.uint8)], [0.0])
    assert scores.shape == (1,) and 0.0 <= scores[0] <= 1.0


def test_manipulation_task_registry_supports_custom_and_transfer_tasks(tmp_path, tokenizer):
    from Navik_VLA.core.exceptions import NavikVLAConfigError
    from Navik_VLA.simulation.tasks import MANIPULATION_TASKS, ManipulationTask, TransferTask

    assert "lift" in MANIPULATION_TASKS and "transfer" in MANIPULATION_TASKS
    cfg = tiny_config(tmp_path)
    cfg.task.kind = "transfer"
    transfer = VlmPpoPipeline(cfg, tokenizer=tokenizer).new_task()
    assert isinstance(transfer, TransferTask) and isinstance(transfer, ManipulationTask)
    assert transfer.state_dim == 27 and transfer.act_dim == 14

    bad = tiny_config(tmp_path)
    bad.task.kind = "nonexistent_task"
    with pytest.raises(NavikVLAConfigError):
        VlmPpoPipeline(bad, tokenizer=tokenizer).new_task()


def test_custom_registered_task_runs_full_pipeline_with_custom_dims(tmp_path, tokenizer, fake_vlm):
    """Any task registered in MANIPULATION_TASKS with its own state/action dims runs end-to-end."""
    import mujoco

    from Navik_VLA.rl.vlm_reward import SimHeightJudge
    from Navik_VLA.simulation.tasks import MANIPULATION_TASKS, ManipulationTask

    custom_name = "_unit_custom_point_task"

    @MANIPULATION_TASKS.register_module(name=custom_name, force=True)
    class _CustomPointTask(ManipulationTask):
        def __init__(self, scene, env, task_cfg):
            del scene, env
            self.cfg = task_cfg
            self._model = mujoco.MjModel.from_xml_string(
                "<mujoco><worldbody><body name='p'><joint name='z' type='slide' axis='0 0 1'/><geom size='0.05'/></body></worldbody><actuator><motor joint='z'/></actuator></mujoco>"
            )
            self._data = mujoco.MjData(self._model)
            self._renderer = mujoco.Renderer(self._model, task_cfg.image_size, task_cfg.image_size)

        @property
        def state_dim(self) -> int:
            return 3

        @property
        def act_dim(self) -> int:
            return 2

        @property
        def max_steps(self) -> int:
            return self.cfg.max_steps

        @property
        def success_threshold(self) -> float:
            return self.cfg.success_height

        @property
        def model(self):
            return self._model

        @property
        def data(self):
            return self._data

        def reset(self, seed: int) -> None:
            del seed
            mujoco.mj_resetData(self._model, self._data)

        def step(self, action: np.ndarray) -> None:
            self._data.qpos[0] += float(action[0]) * 0.015

        def state(self) -> np.ndarray:
            return np.array([float(self._data.qpos[0]), 0.0, 1.0], dtype=np.float32)

        def render(self, renderer: mujoco.Renderer) -> np.ndarray:
            del renderer
            return np.full((self.cfg.image_size, self.cfg.image_size, 3), 128, dtype=np.uint8)

        def new_renderer(self) -> mujoco.Renderer:
            return self._renderer

        def progress(self) -> float:
            return float(max(0.0, self._data.qpos[0]))

        def prepare_expert(self, level: float | None = None) -> None:
            del level

        def expert_action(self, step: int) -> np.ndarray:
            del step
            return np.array([1.0, 0.0], dtype=np.float32)

    try:
        cfg = tiny_config(tmp_path)
        cfg.task.kind = custom_name
        cfg.task.max_steps = 12
        pipeline = VlmPpoPipeline(cfg, judge=SimHeightJudge(), tokenizer=tokenizer)
        trunk, actor = pipeline.new_policy()
        assert actor.net[-1].out_features == 2
        assert trunk.state_mean.shape == (3,)
        pipeline.pretrain()
        fidelity = pipeline.probe()
        assert fidelity.spearman == pytest.approx(1.0)
        before, after = pipeline.train()
        assert before.episodes == after.episodes == 2
    finally:
        MANIPULATION_TASKS.module_dict.pop(custom_name, None)


def test_direct_rl_runs_without_bc_warm_start(tmp_path, tokenizer, fake_vlm, monkeypatch):
    """By default bc_warm_start=False: cli.vlm_ppo.run('all', ...) skips BC and runs RL directly."""
    from Navik_VLA.cli.vlm_ppo import run as vlm_ppo_run

    cfg = tiny_config(tmp_path, judge="sim_height")
    assert cfg.bc_warm_start is False
    called_pretrain = False

    def _forbid_pretrain(_self):
        nonlocal called_pretrain
        called_pretrain = True
        raise AssertionError("BC pretrain() must not be called when bc_warm_start=False")

    monkeypatch.setattr(VlmPpoPipeline, "pretrain", _forbid_pretrain)
    vlm_ppo_run("all", cfg)
    assert called_pretrain is False
    assert not Path(cfg.pretrain.checkpoint).exists()
    assert Path(cfg.ppo.checkpoint).is_file()
    assert (tmp_path / "quadrant.gif").is_file()
    assert (tmp_path / "rollout_task.gif").is_file()
