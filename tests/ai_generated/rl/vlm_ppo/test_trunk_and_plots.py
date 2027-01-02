"""The prompt, the trunk's features, the episode record, the configs and the pictures."""

import json
from pathlib import Path

import numpy as np
import torch
from hale_core.config import load_registered_config
from PIL import Image

from Navik_VLA.core.config.tokens import get_token_id
from Navik_VLA.rl.config import VlmPpoConfig  # noqa: F401  (registers the schema)
from Navik_VLA.rl.config.trunk_config import TrunkConfig
from Navik_VLA.rl.policy.hale_trunk import HaleTrunk
from Navik_VLA.rl.policy.prompt_encoder import PromptEncoder
from Navik_VLA.rl.vlm_reward.judged_episode import JudgedEpisode
from Navik_VLA.visualization.vlm_ppo.fidelity_plot import FidelityPlot
from Navik_VLA.visualization.vlm_ppo.quadrant_film import QuadrantFilm
from Navik_VLA.visualization.vlm_ppo.reward_film import RewardFilm
from Navik_VLA.visualization.vlm_ppo.training_plot import TrainingPlot

ROOT = Path(__file__).resolve().parents[4]
SMALL = TrunkConfig(img_size=32, emb_dim=64, num_layers=1, num_heads=4)


def test_every_shipped_config_loads():
    for name in ("vlm_ppo", "vlm_ppo_sim_height", "vlm_ppo_smoke"):
        config = load_registered_config(ROOT / "configs" / "rl" / f"{name}.yaml", schema="vlm_ppo")
        assert config.variant == name


def test_prompt_has_one_image_state_and_action_slot(tokenizer):
    from Navik_VLA.simulation.config.task_config import TaskConfig

    for instruction in ("Lift the bar.", TaskConfig().instruction):
        ids, mask = PromptEncoder("unused", 32, tokenizer).encode(instruction)
        for name in ("image_token", "state_token", "action_token"):
            assert (ids == get_token_id(f"{name}_id")).sum() == 1
        assert ids.shape == mask.shape


def test_trunk_features_depend_on_the_image(tokenizer):
    torch.manual_seed(0)
    prompt = PromptEncoder("unused", 32, tokenizer).encode("Lift the bar.")
    trunk = HaleTrunk(SMALL, 27, prompt).eval()
    images = torch.zeros(2, 32, 32, 3, dtype=torch.uint8)
    images[1] = 255
    with torch.no_grad():
        features = trunk(images, torch.zeros(2, 27))
    assert features.shape == (2, trunk.feature_dim)
    assert not torch.allclose(features[0], features[1])


def test_success_uses_the_true_final_lift():
    empty = np.zeros(2)
    episode = JudgedEpisode(empty, empty, empty, empty, np.ones(2), False,
                            lifts=np.array([0.1, 0.02]), success_height=0.06)
    assert not episode.success  # a high reward and an earlier peak are not success


def test_pictures_are_written(tmp_path):
    for name in ("before", "after"):
        np.savez(tmp_path / f"{name}.npz", frames=np.zeros((3, 16, 16, 3), np.uint8),
                 scores=np.linspace(0, 1, 3), lifts=np.linspace(0, 0.1, 15),
                 score_steps=np.array([4, 9, 14]))
    row = {"iteration": 0, "judge_score": 0.5, "final_lift": 0.02, "success_rate": 0.0}
    (tmp_path / "results.json").write_text(json.dumps({"history": [row, {**row, "iteration": 1}]}))
    (tmp_path / "fidelity.json").write_text(
        json.dumps({"lifts": [0, 0.1], "scores": [0.1, 0.9], "spearman": 1.0, "auc": 1.0})
    )
    film = RewardFilm().render(tmp_path, tmp_path / "film.gif")
    with Image.open(film) as gif:
        assert gif.n_frames == 3
    qfilm = QuadrantFilm().render(tmp_path, tmp_path / "quadrant.gif")
    with Image.open(qfilm) as qgif:
        assert qgif.n_frames == 3
    assert qfilm.with_suffix(".png").is_file()
    assert TrainingPlot().render({"run": tmp_path}, tmp_path / "t.png").is_file()
    assert FidelityPlot().render(tmp_path, tmp_path / "f.png").is_file()


def test_vlm_ppo_visualize_defaults_to_quadrant_only(tmp_path):
    from types import SimpleNamespace

    from Navik_VLA.cli.vlm_ppo import parse_args, run

    assert parse_args(["visualize"]).all_plots is False
    assert parse_args(["visualize", "--all_plots"]).all_plots is True

    for name in ("before", "after"):
        np.savez(
            tmp_path / f"{name}.npz",
            frames=np.zeros((2, 16, 16, 3), np.uint8),
            scores=np.linspace(0, 1, 2),
            lifts=np.linspace(0, 0.1, 6),
            score_steps=np.array([2, 5]),
        )
    row = {"iteration": 0, "judge_score": 0.5, "final_lift": 0.02, "success_rate": 0.0}
    (tmp_path / "results.json").write_text(json.dumps({"history": [row, {**row, "iteration": 1}]}))
    cfg = SimpleNamespace(output_dir=str(tmp_path), device="cpu", judge=SimpleNamespace(name="test_judge"))

    run("visualize", cfg, all_plots=False)
    assert (tmp_path / "quadrant.gif").is_file()
    assert (tmp_path / "quadrant.png").is_file()
    assert (tmp_path / "rollout_model_view.gif").is_file()
    assert (tmp_path / "world_model_action.gif").is_file()
    assert (tmp_path / "rollout_task.gif").is_file()
    assert not (tmp_path / "reward_film.gif").exists()
    assert not (tmp_path / "training.png").exists()

    run("visualize", cfg, all_plots=True)
    assert (tmp_path / "reward_film.gif").is_file()
    assert (tmp_path / "training.png").is_file()
