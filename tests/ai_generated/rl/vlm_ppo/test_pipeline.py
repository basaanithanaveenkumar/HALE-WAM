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

from Halo_VLA.rl.vlm_ppo.reward import VlmRatingJudge  # noqa: E402
from Halo_VLA.rl.vlm_ppo.rollout.judged_rollout_pool import JudgedRolloutPool  # noqa: E402
from Halo_VLA.rl.vlm_ppo.task.lift_expert import LiftExpert  # noqa: E402
from Halo_VLA.rl.vlm_ppo.vlm_ppo_pipeline import VlmPpoPipeline  # noqa: E402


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
