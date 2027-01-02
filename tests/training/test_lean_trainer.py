"""Unit tests for ``lean_trainer`` unified WebDataset teacher-target integration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch.utils.data import DataLoader, Dataset

from Navik_VLA.training.lean_trainer import _prepare_dataloaders


class _FakeSourceDataset(Dataset):
    """Minimal dataset exposing intrinsics metadata and a tokenizer."""

    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(pad_token_id=0)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {"idx": idx}

    def has_dataset_intrinsics(self) -> bool:
        return True


class _FakeWebDatasetStream(Dataset):
    """Simulates a WebDataset stream containing embedded teacher targets."""

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "depth_now": torch.zeros(1, 1, 16, 16, dtype=torch.float32),
            "future_geometry": torch.zeros(2, 4, 16, 16, dtype=torch.float32),
            "future_depth_residual": torch.zeros(2, 1, 16, 16, dtype=torch.float32),
            "future_valid": torch.ones(2, 1, 16, 16, dtype=torch.float32),
            "future_dino_targets": torch.zeros(2, 4, 16, dtype=torch.float16),
        }


def test_prepare_dataloaders_passes_config_and_device_to_webdataset() -> None:
    """``_prepare_dataloaders`` routes train loading through WebDataset with config and device."""
    source_ds = _FakeSourceDataset()
    base_loader = DataLoader(source_ds, batch_size=2)
    wrapped_loader = DataLoader(_FakeWebDatasetStream(), batch_size=2)

    args = SimpleNamespace(
        dataset="pretrain_mix",
        subset="interleave-temporal",
        batch_size=2,
        num_workers=0,
        val_fraction=0.0,
        val_seed=0,
        max_seq_len=32,
        action_dim=7,
        state_dim=7,
        action_chunk_size=4,
        num_predict_frames=2,
        prediction_horizon_seconds=None,
        history_horizon_seconds=None,
        stride_horizon_seconds=None,
        max_samples=2,
        action_decoding="flow",
        action_token_bins=64,
        action_token_steps=None,
        camera_source="auto",
        prompt_template="auto",
        llm_backbone=None,
        webdataset=True,
    )
    session = MagicMock()
    session.device = torch.device("cpu")
    session.shard_loader.side_effect = lambda loader, shuffle=True: loader
    config = SimpleNamespace(
        img_size=224,
        img_mean=(0.485, 0.456, 0.406),
        img_std=(0.229, 0.224, 0.225),
        enable_visual_dit=True,
        world_model_targets=("rgb", "depth", "dino"),
    )

    with (
        patch("Navik_VLA.training.lean_trainer.build_train_dataloader", return_value=base_loader),
        patch("Navik_VLA.training.lean_trainer.WebDatasetCliOptions.prepare_loader", return_value=wrapped_loader) as mock_prep,
    ):
        train_loader, _val, _tok, _label, returned_source = _prepare_dataloaders(
            args, MagicMock(), config, session
        )

    assert returned_source is source_ds
    assert hasattr(returned_source, "has_dataset_intrinsics")
    mock_prep.assert_called_once_with(
        base_loader, args, config=config, device=torch.device("cpu"), split="train"
    )
    batch = next(iter(train_loader))
    assert batch["depth_now"].shape == (2, 1, 1, 16, 16)
    assert batch["future_geometry"].shape == (2, 2, 4, 16, 16)
    assert batch["future_depth_residual"].shape == (2, 2, 1, 16, 16)
    assert batch["future_valid"].shape == (2, 2, 1, 16, 16)
    assert batch["future_dino_targets"].shape == (2, 2, 4, 16)


def test_evaluator_consumes_embedded_shard_teacher_targets() -> None:
    """``VLAEvaluator.run`` forwards embedded shard teacher tensors directly to ``step``."""
    from Navik_VLA.training.evaluator import VLAEvaluator

    seen_batches: list[dict] = []

    class _FakeStep:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(1, 1)

        def __call__(self, batch: dict):
            seen_batches.append(batch)
            return SimpleNamespace(total=0.0, lang=0.0, act=0.0, vis=0.0, vis_sub={}, action_hiddens=None)

    shard_batch = {
        "depth_now": torch.zeros(1, 1, 1, 16, 16),
        "future_geometry": torch.zeros(1, 2, 4, 16, 16),
        "future_depth_residual": torch.zeros(1, 2, 1, 16, 16),
        "future_valid": torch.ones(1, 2, 1, 16, 16),
        "future_dino_targets": torch.zeros(1, 2, 4, 16, dtype=torch.float16),
        "actions": torch.zeros(1, 4, 7),
        "action_mask": torch.ones(1, 4),
    }
    VLAEvaluator().run(_FakeStep(), [shard_batch], torch.device("cpu"))
    assert len(seen_batches) == 1
    assert seen_batches[0]["future_geometry"].shape == (1, 2, 4, 16, 16)
    assert seen_batches[0]["future_valid"].shape == (1, 2, 1, 16, 16)
    assert seen_batches[0]["future_dino_targets"].shape == (1, 2, 4, 16)
