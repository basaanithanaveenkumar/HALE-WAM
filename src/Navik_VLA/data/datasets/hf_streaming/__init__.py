"""Per-robot & LIBERO Hugging Face streaming datasets (pretraining, mid-training and finetuning)."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn

from .egocentric_dataset import DEFAULT_EGOCENTRIC_REPO, StreamingEgocentricDataset
from .hf_streaming_config import LIBERO_SUITE_REPOS, ROBOT_DEFAULT_REPOS, HFStreamingConfig
from .hf_streaming_dataset import StreamingRobotDataset
from .libero_dataset import StreamingLiberoDataset


def _dataloader_perf_kwargs(
    num_workers: int,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    *,
    cuda_in_workers: bool = False,
    spawn_workers: bool = False,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
        if spawn_workers or (cuda_in_workers and torch.cuda.is_available()):
            # Avoid post-fork futex deadlocks (PyAV / PyArrow / tokenizers / CUDA) in child workers.
            kwargs["multiprocessing_context"] = "spawn"
    return kwargs


def build_egocentric_streaming_dataloader(
    *,
    repo_id: str | None = None,
    egocentric_config: str = "default",
    batch_size: int = 4,
    num_workers: int = 4,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 256,
    action_dim: int = 20,
    state_dim: int = 20,
    num_sample_frames: int = 3,
    num_predict_frames: int = 5,
    frame_stride: int = 5,
    prediction_horizon_seconds: float | None = None,
    history_horizon_seconds: float | None = None,
    stride_horizon_seconds: float | None = None,
    action_horizon: int = 16,
    all_moments: bool = False,
    max_samples: int | None = 500,
    max_episodes: int | None = None,
    action_tokens: bool = False,
    action_token_bins: int = 256,
    action_token_steps: int | None = None,
    camera_source: str = "none",
    geocalib_weights: str = "pinhole",
    run_geocalib_in_workers: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    prompt_template: str = "auto",
    system_prompt: str | None = None,
    llm_backbone: str | None = None,
) -> DataLoader:
    """Build a parallel streaming PyTorch ``DataLoader`` over human egocentric hand manipulation."""
    cfg = HFStreamingConfig(
        repo_id=repo_id or DEFAULT_EGOCENTRIC_REPO,
        img_size=img_size,
        max_seq_len=max_seq_len,
        action_dim=action_dim,
        state_dim=state_dim,
        num_sample_frames=num_sample_frames,
        num_predict_frames=num_predict_frames,
        frame_stride=frame_stride,
        prediction_horizon_seconds=prediction_horizon_seconds,
        history_horizon_seconds=history_horizon_seconds,
        stride_horizon_seconds=stride_horizon_seconds,
        action_horizon=action_horizon,
        all_moments=all_moments,
        max_samples=max_samples,
        max_episodes=max_episodes,
        action_tokens=action_tokens,
        action_token_bins=action_token_bins,
        action_token_steps=action_token_steps,
        camera_source=camera_source,
        geocalib_weights=geocalib_weights,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        prompt_template=prompt_template,
        system_prompt=system_prompt,
        llm_backbone=llm_backbone,
    )
    ds = StreamingEgocentricDataset(
        cfg,
        tokenizer=tokenizer,
        egocentric_config=egocentric_config,
        run_geocalib_in_workers=run_geocalib_in_workers,
    )
    uses_geocalib_in_workers = camera_source != "none" and run_geocalib_in_workers
    if uses_geocalib_in_workers and num_workers > 0:
        from Navik_VLA.data.camera import GeoCalibEstimator

        try:
            GeoCalibEstimator.ensure_weights_cached(geocalib_weights)
        except OSError:
            pass
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
        **_dataloader_perf_kwargs(
            num_workers,
            prefetch_factor,
            persistent_workers,
            cuda_in_workers=uses_geocalib_in_workers,
            spawn_workers=True,
        ),
    )


def build_libero_streaming_dataloader(
    *,
    libero_suite: str = "all",
    repo_id: str | None = None,
    batch_size: int = 4,
    num_workers: int = 4,
    tokenizer: Any = None,
    img_size: int = 224,
    max_seq_len: int = 256,
    action_dim: int = 7,
    state_dim: int = 8,
    num_sample_frames: int = 3,
    num_predict_frames: int = 5,
    frame_stride: int = 5,
    action_horizon: int = 16,
    all_moments: bool = True,
    max_samples: int | None = 2000,
    include_wrist_camera: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    prompt_template: str = "auto",
    llm_backbone: str | None = None,
) -> DataLoader:
    """Build a parallel streaming PyTorch ``DataLoader`` over any LIBERO suite."""
    cfg = HFStreamingConfig(
        repo_id=repo_id,
        robot=f"libero_{libero_suite}" if libero_suite != "all" else "libero",
        libero_suite=libero_suite,
        include_wrist_camera=include_wrist_camera,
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
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        prompt_template=prompt_template,
        llm_backbone=llm_backbone,
    )
    ds = StreamingLiberoDataset(cfg, tokenizer=tokenizer)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
        **_dataloader_perf_kwargs(num_workers, prefetch_factor, persistent_workers),
    )


def build_hf_streaming_dataloader(
    *,
    robot: str = "aloha",
    repo_id: str | None = None,
    stage: str = "pretrain",
    batch_size: int = 4,
    num_workers: int = 4,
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
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    prompt_template: str = "auto",
    llm_backbone: str | None = None,
) -> DataLoader:
    """Build a parallel PyTorch ``DataLoader`` backed by :class:`StreamingRobotDataset` or :class:`StreamingLiberoDataset`."""
    if robot == "libero" or robot.startswith("libero_"):
        suite = "all" if robot == "libero" else robot.removeprefix("libero_")
        return build_libero_streaming_dataloader(
            libero_suite=suite,
            repo_id=repo_id,
            batch_size=batch_size,
            num_workers=num_workers,
            tokenizer=tokenizer,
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
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            prompt_template=prompt_template,
            llm_backbone=llm_backbone,
        )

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
        max_episodes=max_episodes,
        action_tokens=action_tokens,
        action_token_bins=action_token_bins,
        action_token_steps=action_token_steps,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        prompt_template=prompt_template,
        llm_backbone=llm_backbone,
    )
    ds = StreamingRobotDataset(cfg, tokenizer=tokenizer)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
        **_dataloader_perf_kwargs(num_workers, prefetch_factor, persistent_workers),
    )


__all__ = [
    "HFStreamingConfig",
    "LIBERO_SUITE_REPOS",
    "ROBOT_DEFAULT_REPOS",
    "StreamingEgocentricDataset",
    "StreamingLiberoDataset",
    "StreamingRobotDataset",
    "build_egocentric_streaming_dataloader",
    "build_hf_streaming_dataloader",
    "build_libero_streaming_dataloader",
]
