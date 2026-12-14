"""Per-robot Hugging Face streaming datasets (pretraining, mid-training and finetuning)."""

from __future__ import annotations

from typing import Any

from torch.utils.data import DataLoader

from Halo_VLA.dataloader.eo_dataset import eo_collate_fn

from .egocentric_dataset import StreamingEgocentricDataset
from .hf_streaming_config import ROBOT_DEFAULT_REPOS, HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset


def build_egocentric_streaming_dataloader(
    *,
    repo_id: str | None = None,
    egocentric_config: str = "egodex_test",
    batch_size: int = 4,
    num_workers: int = 0,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 256,
    action_dim: int = 14,
    state_dim: int = 14,
    num_sample_frames: int = 3,
    num_predict_frames: int = 5,
    frame_stride: int = 5,
    action_horizon: int = 16,
    all_moments: bool = False,
    max_samples: int | None = 500,
) -> DataLoader:
    """Build a streaming PyTorch ``DataLoader`` over human egocentric hand videos."""
    cfg = HFStreamingConfig(
        repo_id=repo_id or "jesbu1/egodex_rfm",
        img_size=img_size,
        max_seq_len=max_seq_len,
        action_dim=action_dim,
        state_dim=state_dim,
        num_sample_frames=num_sample_frames,
        num_predict_frames=num_predict_frames,
        frame_stride=frame_stride,
        action_horizon=action_horizon,
        all_moments=all_moments,
        max_samples=max_samples,
        action_tokens=False,
    )
    ds = StreamingEgocentricDataset(cfg, tokenizer=tokenizer, egocentric_config=egocentric_config)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
    )


def build_hf_streaming_dataloader(
    *,
    robot: str = "aloha",
    repo_id: str | None = None,
    stage: str = "pretrain",
    batch_size: int = 4,
    num_workers: int = 0,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 256,
    action_dim: int = 14,
    state_dim: int = 14,
    num_sample_frames: int = 3,
    num_predict_frames: int = 5,
    frame_stride: int = 5,
    action_horizon: int = 16,
    all_moments: bool = True,
    max_samples: int | None = 2000,
    action_tokens: bool = False,
    action_token_bins: int = 256,
    action_token_steps: int | None = None,
) -> DataLoader:
    """Build a PyTorch ``DataLoader`` backed by :class:`StreamingRobotDataset`."""
    cfg = HFStreamingConfig(
        repo_id=repo_id,
        robot=robot,
        stage=stage,
        img_size=img_size,
        max_seq_len=max_seq_len,
        action_dim=action_dim,
        state_dim=state_dim,
        num_sample_frames=num_sample_frames,
        num_predict_frames=num_predict_frames,
        frame_stride=frame_stride,
        action_horizon=action_horizon,
        all_moments=all_moments,
        max_samples=max_samples,
        action_tokens=action_tokens,
        action_token_bins=action_token_bins,
        action_token_steps=action_token_steps,
    )
    ds = StreamingRobotDataset(cfg, tokenizer=tokenizer)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
    )


__all__ = [
    "HFStreamingConfig",
    "ROBOT_DEFAULT_REPOS",
    "StreamingRobotDataset",
    "build_hf_streaming_dataloader",
]
