"""Tests for universal LIBERO suite streaming and fast streaming optimizations."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from Halo_VLA.data.datasets.hf_streaming import (
    LIBERO_SUITE_REPOS,
    ROBOT_DEFAULT_REPOS,
    HFStreamingConfig,
    StreamingLiberoDataset,
    build_egocentric_streaming_dataloader,
    build_hf_streaming_dataloader,
    build_libero_streaming_dataloader,
)
from Halo_VLA.training.train_arg_parser import parse_args
from Halo_VLA.training.train_dataloaders import build_train_dataloader


class _CountingTokenizer:
    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.eos_token = "</s>"
        self.pad_token_id = 0
        self.vocab = {"<pad>": 0, "</s>": 1}
        self.calls = 0

    def get_vocab(self) -> dict[str, int]:
        return self.vocab

    def add_special_tokens(self, mapping: dict[str, list[str]]) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                added += 1
        return added

    def __call__(self, text: str, max_length: int = 256, truncation: bool = True, padding: bool = False,
                 return_tensors: str | None = None, add_special_tokens: bool = True):
        del max_length, truncation, padding, add_special_tokens
        import torch

        self.calls += 1
        ids = [i % 10 + 1 for i, _ in enumerate(text.split())]
        if not ids:
            ids = [1]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@pytest.mark.parametrize(
    ("suite", "expected_repo"),
    [
        ("all", "HuggingFaceVLA/libero"),
        ("spatial", "lerobot/libero_spatial_image"),
        ("object", "lerobot/libero_object_image"),
        ("goal", "lerobot/libero_goal_image"),
        ("10", "lerobot/libero_10_image"),
        ("100", "HuggingFaceVLA/libero"),
        ("pi", "physical-intelligence/libero"),
    ],
)
def test_all_libero_suites_resolve(suite: str, expected_repo: str) -> None:
    assert LIBERO_SUITE_REPOS[suite] == expected_repo
    cfg = HFStreamingConfig(robot="libero", libero_suite=suite)
    assert cfg.resolved_repo_id() == expected_repo
    if suite != "all":
        cfg_robot = HFStreamingConfig(robot=f"libero_{suite}")
        assert cfg_robot.resolved_repo_id() == expected_repo
        assert ROBOT_DEFAULT_REPOS[f"libero_{suite}"] == expected_repo


def test_libero_dataset_schemas_and_prompt_token_caching() -> None:
    tok = _CountingTokenizer()
    cfg = HFStreamingConfig(
        robot="libero",
        libero_suite="spatial",
        img_size=32,
        action_dim=7,
        state_dim=8,
        num_sample_frames=2,
        num_predict_frames=2,
        frame_stride=1,
        action_horizon=4,
        all_moments=True,
    )
    ds = StreamingLiberoDataset(cfg, tokenizer=tok)
    ds._task_lookup = {0: "pick up the black bowl"}

    img = Image.fromarray(np.full((24, 24, 3), 120, dtype=np.uint8))
    wrist = Image.fromarray(np.full((24, 24, 3), 60, dtype=np.uint8))

    # Schema 1: lerobot/libero_*_image + HuggingFaceVLA/libero
    ep_lerobot = [
        {
            "episode_index": 0,
            "frame_index": i,
            "task_index": 0,
            "observation.images.image": img,
            "observation.images.wrist_image": wrist,
            "observation.state": [0.1] * 8,
            "action": [0.2] * 7,
        }
        for i in range(6)
    ]
    samples = list(ds._episode_windows(ep_lerobot))
    assert len(samples) == 6
    assert samples[0]["images"].shape == (3, 3, 32, 32)  # 2 primary frames + 1 wrist frame
    assert samples[0]["future_frames"].shape == (2, 3, 32, 32)
    assert samples[0]["actions"].shape[1] == 7
    assert samples[0]["states"].shape == (1, 8)
    # _tokenise calls tokenizer twice once, then reuses cache for remaining 5 frames.
    assert tok.calls == 2

    # Schema 2: physical-intelligence/libero (image, wrist_image, state, actions)
    ep_pi = [
        {
            "episode_index": 1,
            "frame_index": i,
            "task_index": 0,
            "image": img,
            "wrist_image": wrist,
            "state": [0.3] * 8,
            "actions": [0.4] * 7,
        }
        for i in range(4)
    ]
    samples_pi = list(ds._episode_windows(ep_pi))
    assert len(samples_pi) == 4
    assert tok.calls == 2  # still cached across identical task text!


def test_streaming_dataloaders_respect_num_workers_and_libero_routing() -> None:
    tok = _CountingTokenizer()
    l_libero = build_libero_streaming_dataloader(libero_suite="goal", num_workers=3, tokenizer=tok, batch_size=2)
    assert l_libero.num_workers == 3
    assert l_libero.prefetch_factor == 2
    assert l_libero.persistent_workers is True
    assert isinstance(l_libero.dataset, StreamingLiberoDataset)
    assert l_libero.dataset.repo_id == "lerobot/libero_goal_image"

    l_hf = build_hf_streaming_dataloader(robot="libero_10", num_workers=2, tokenizer=tok, batch_size=2)
    assert l_hf.num_workers == 2
    assert isinstance(l_hf.dataset, StreamingLiberoDataset)
    assert l_hf.dataset.repo_id == "lerobot/libero_10_image"

    l_ego = build_egocentric_streaming_dataloader(num_workers=2, tokenizer=tok, batch_size=2)
    assert l_ego.num_workers == 2

    args = parse_args(["--dataset", "libero", "--libero_suite", "object", "--num_workers", "2", "--world_model_targets", "rgb"])
    loader = build_train_dataloader(args, 224, tokenizer=tok)
    assert loader.num_workers == 2
    assert loader.dataset.repo_id == "lerobot/libero_object_image"


def test_pre_decode_worker_sharding_skips_other_workers_episodes() -> None:
    tok = _CountingTokenizer()
    cfg = HFStreamingConfig(
        robot="libero",
        libero_suite="all",
        img_size=16,
        action_dim=7,
        state_dim=8,
        num_sample_frames=1,
        num_predict_frames=1,
        frame_stride=1,
        max_samples=4,
    )
    ds = StreamingLiberoDataset(cfg, tokenizer=tok)
    ds._task_lookup = {0: "task"}
    img = Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8))
    rows = [
        {"episode_index": ep, "frame_index": f, "task_index": 0, "observation.images.image": img, "observation.state": [0.0] * 8, "action": [0.0] * 7}
        for ep in range(4)
        for f in range(2)
    ]

    class _FakeWorker:
        id = 1
        num_workers = 2

    with (
        patch("datasets.load_dataset", return_value=iter(rows)),
        patch("Halo_VLA.data.datasets.hf_streaming.libero_dataset.get_worker_info", return_value=_FakeWorker()),
        patch.object(ds, "_episode_windows", wraps=ds._episode_windows) as spy_windows,
    ):
        got = list(ds)
        # Worker 1/2 owns odd episodes (1 and 3), yielding 2 samples from ep 1 (capped by worker_limit=2).
        assert len(got) == 2
        assert all(call.args[0][0]["episode_index"] % 2 == 1 for call in spy_windows.call_args_list)


def test_libero_finetune_yaml_loads() -> None:
    from pathlib import Path

    from hale_core.config import load_registered_config

    import Halo_VLA.core.config.run_config  # noqa: F401

    cfg = load_registered_config(Path("configs/robots/libero_finetune.yaml"), schema="vla")
    assert cfg.data.dataset == "libero"
    assert cfg.data.hf_stream.libero_suite == "all"
    assert cfg.data.num_workers == 4
