"""Dataset, config and policy agree. Needs the generated ALOHA data; skipped without it."""

from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "outputs" / "data" / "aloha_bimanual"
pytestmark = pytest.mark.skipif(not DATA.is_dir(), reason="ALOHA dataset not present")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from Navik_VLA.data.datasets.droid_dataset import DROIDDataset
    from Navik_VLA.data.datasets.droid_dataset.droid_config import DROIDConfig

    config = DROIDConfig(
        data_root=str(DATA),
        img_size=224,
        max_seq_len=256,
        action_dim=14,
        state_dim=14,
        action_horizon=16,
        num_sample_frames=3,
        num_predict_frames=5,
        frame_stride=5,
        max_samples=1,
        normalize=True,
        all_moments=True,
        frame_cache_dir=str(tmp_path_factory.mktemp("frames")),
    )
    return DROIDDataset(config=config)


def test_every_moment_is_used_including_the_first(dataset):
    assert len(dataset) == dataset.episodes[0]["length"]
    first = dataset[0]
    torch.testing.assert_close(first["images"][0], first["images"][2])  # no history yet
    assert len(dataset[len(dataset) - 1]["actions"]) == 1


def test_policy_builds_the_same_inputs_as_training(dataset, tmp_path):
    from Navik_VLA.core.config import NavikVLMConfig
    from Navik_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler
    from Navik_VLA.evaluation.rollout import ChunkPolicy

    stats = tmp_path / "stats.json"
    JointScaler.save(stats, dataset.action_scaler, dataset.state_scaler)
    model = torch.nn.Module()
    model.config = NavikVLMConfig(img_size=224, num_visual_predict_frames=5)  # the real config class
    policy = ChunkPolicy(model, stats, tokenizer=dataset.tokenizer)

    t, episode = 20, dataset.episodes[0]
    item = dataset[t]  # also fills the frame cache
    raw = np.load(next(Path(dataset.cfg.frame_cache_dir).rglob("*.npy")))
    _, states, _ = dataset._load_episode_parquet(episode["data_path"])
    batch = policy.batch(list(raw[: t + 1]), states[t], episode["task"])

    torch.testing.assert_close(batch["images"][0], item["images"])
    torch.testing.assert_close(batch["states"][0], item["states"])
    torch.testing.assert_close(batch["input_ids"][0], item["input_ids"])


def test_configs_parse_with_the_bc_options():
    from Navik_VLA.training.train_arg_parser import parse_args

    for name, dim in (("aloha_bimanual", 14), ("g1_humanoid", 29)):
        args = parse_args(["--config", str(ROOT / "configs" / f"{name}_bc.yaml")])
        assert args.droid_normalize and args.droid_all_moments
        assert args.action_dim == dim and args.droid_data_root.endswith(name)
    assert parse_args([]).droid_normalize is False  # other runs are unaffected
