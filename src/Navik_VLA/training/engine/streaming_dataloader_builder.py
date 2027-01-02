"""Builders for streaming Hugging Face and MuJoCo simulation BC training dataloaders."""

from __future__ import annotations

import argparse
from typing import Any

import torch
from torch.utils.data import DataLoader

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.data.datasets.hf_streaming import (
    build_egocentric_streaming_dataloader,
    build_hf_streaming_dataloader,
    build_libero_streaming_dataloader,
)
from Navik_VLA.data.datasets.hf_streaming.airbot_mmk2_dataset import build_airbot_mmk2_dataloader
from Navik_VLA.data.datasets.hf_streaming.pretrain_mix_dataset import build_pretrain_mix_dataloader
from Navik_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader


class StreamingDataloaderBuilder:
    """Constructs hf_stream, libero, egocentric, airbot_mmk2, pretrain_mix, and simulation_bc loaders."""

    @staticmethod
    def horizon_arg(args: argparse.Namespace, name: str) -> float | None:
        """Return positive horizon float or ``None`` when disabled."""
        value = getattr(args, name, None)
        return float(value) if value is not None and value > 0 else None

    @staticmethod
    def build_hf_stream(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """Per-robot & LIBERO streaming dataset on Hugging Face Hub."""
        if getattr(args, "val_fraction", 0.0) > 0:
            raise NavikVLAConfigError("hf_stream is a streaming IterableDataset and does not support val_fraction > 0")
        return build_hf_streaming_dataloader(
            robot=args.hf_robot,
            repo_id=args.hf_repo_id,
            stage=args.hf_stage,
            batch_size=args.batch_size,
            num_workers=getattr(args, "num_workers", 4),
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            frame_stride=args.moma_frame_stride,
            action_horizon=args.action_chunk_size,
            all_moments=args.droid_all_moments,
            max_samples=args.max_samples,
            max_episodes=getattr(args, "max_episodes", None),
            action_tokens=args.action_decoding != "flow",
            action_token_bins=args.action_token_bins,
            action_token_steps=args.action_token_steps or args.action_chunk_size,
            prompt_template=getattr(args, "prompt_template", "auto"),
            llm_backbone=getattr(args, "llm_backbone", None),
        )

    @staticmethod
    def build_libero(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """All LIBERO benchmark suites streamed directly from Hugging Face Hub."""
        if getattr(args, "val_fraction", 0.0) > 0:
            raise NavikVLAConfigError("libero is a streaming IterableDataset and does not support val_fraction > 0")
        return build_libero_streaming_dataloader(
            libero_suite=getattr(args, "libero_suite", "all"),
            repo_id=getattr(args, "hf_repo_id", None),
            batch_size=args.batch_size,
            num_workers=getattr(args, "num_workers", 4),
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            frame_stride=args.moma_frame_stride,
            action_horizon=args.action_chunk_size,
            all_moments=args.droid_all_moments,
            max_samples=args.max_samples,
            include_wrist_camera=getattr(args, "libero_wrist_camera", True),
            prompt_template=getattr(args, "prompt_template", "auto"),
            llm_backbone=getattr(args, "llm_backbone", None),
        )

    @classmethod
    def build_egocentric(cls, args: argparse.Namespace, img_size: int, tokenizer: Any, **overrides: Any) -> DataLoader:
        """Streaming human egocentric hand dataset."""
        if "repo_id" not in overrides and getattr(args, "val_fraction", 0.0) > 0:
            raise NavikVLAConfigError("egocentric is a streaming IterableDataset and does not support val_fraction > 0")
        return build_egocentric_streaming_dataloader(
            repo_id=overrides.get("repo_id", getattr(args, "hf_repo_id", None)),
            egocentric_config=getattr(args, "egocentric_config", "default"),
            batch_size=args.batch_size,
            num_workers=overrides.get("num_workers", getattr(args, "num_workers", 4)),
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            frame_stride=args.moma_frame_stride,
            prediction_horizon_seconds=cls.horizon_arg(args, "prediction_horizon_seconds"),
            history_horizon_seconds=cls.horizon_arg(args, "history_horizon_seconds"),
            stride_horizon_seconds=cls.horizon_arg(args, "stride_horizon_seconds"),
            action_horizon=args.action_chunk_size,
            all_moments=args.droid_all_moments,
            max_samples=overrides.get("max_samples", args.max_samples),
            max_episodes=getattr(args, "max_episodes", None),
            action_tokens=args.action_decoding != "flow",
            action_token_bins=args.action_token_bins,
            action_token_steps=args.action_token_steps or args.action_chunk_size,
            camera_source=getattr(args, "camera_source", "auto"),
            geocalib_weights=getattr(args, "geocalib_weights", "pinhole"),
            run_geocalib_in_workers=False,
            prompt_template=getattr(args, "prompt_template", "auto"),
            system_prompt=getattr(args, "system_prompt", None),
            llm_backbone=getattr(args, "llm_backbone", None),
        )

    @classmethod
    def build_simulation_bc(cls, args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """Behavior Cloning demonstrations generated directly from MuJoCo simulation."""
        predict_cams = getattr(args, "sim_predict_cameras", None)
        return build_simulation_bc_dataloader(
            batch_size=args.batch_size,
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            num_world_tokens_per_frame=max(1, int(getattr(args, "num_world_tokens_per_frame", 1))),
            num_action_query_tokens=max(1, int(getattr(args, "num_action_query_tokens", 1))),
            frame_stride=args.moma_frame_stride,
            prediction_horizon_seconds=cls.horizon_arg(args, "prediction_horizon_seconds"),
            history_horizon_seconds=cls.horizon_arg(args, "history_horizon_seconds"),
            stride_horizon_seconds=cls.horizon_arg(args, "stride_horizon_seconds"),
            action_horizon=args.action_chunk_size,
            max_samples=args.max_samples,
            max_episodes=getattr(args, "max_episodes", None),
            action_tokens=args.action_decoding != "flow",
            action_token_bins=args.action_token_bins,
            action_token_steps=args.action_token_steps or args.action_chunk_size,
            camera_source=getattr(args, "camera_source", "auto"),
            cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
            predict_cameras=tuple(predict_cams) if predict_cams else None,
            task_kind=getattr(args, "sim_task", "transfer"),
            num_tasks=getattr(args, "sim_num_tasks", 50),
            prompt_template=getattr(args, "prompt_template", "auto"),
            system_prompt=getattr(args, "system_prompt", None),
            llm_backbone=getattr(args, "llm_backbone", None),
        )

    @classmethod
    def build_airbot_mmk2(cls, args: argparse.Namespace, img_size: int, tokenizer: Any, **overrides: Any) -> DataLoader:
        """RoboCOIN/Airbot_MMK2_stack_cup streaming dataset (Apache-2.0, 36-DoF)."""
        repo_id = overrides.get("repo_id", getattr(args, "hf_repo_id", None) or "RoboCOIN/Airbot_MMK2_stack_cup")
        return build_airbot_mmk2_dataloader(
            repo_id=repo_id,
            batch_size=args.batch_size,
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            frame_stride=args.moma_frame_stride,
            prediction_horizon_seconds=cls.horizon_arg(args, "prediction_horizon_seconds"),
            history_horizon_seconds=cls.horizon_arg(args, "history_horizon_seconds"),
            stride_horizon_seconds=cls.horizon_arg(args, "stride_horizon_seconds"),
            action_horizon=args.action_chunk_size,
            max_samples=overrides.get("max_samples", args.max_samples),
            max_episodes=getattr(args, "max_episodes", None),
            prompt_template=getattr(args, "prompt_template", "auto"),
            system_prompt=getattr(args, "system_prompt", None),
            llm_backbone=getattr(args, "llm_backbone", None),
        )

    @classmethod
    def build_pretrain_mix(cls, args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """Interleaved mixture of human egocentric + RoboCOIN/Airbot_MMK2_stack_cup."""
        half = (args.max_samples // 2) if args.max_samples is not None else None
        ego_repo = getattr(args, "hf_repo_id", None) or "arete-robotics/egocentric-10k-actions-sample"
        ego_loader = cls.build_egocentric(args, img_size, tokenizer, repo_id=ego_repo, num_workers=0, max_samples=half)
        airbot_loader = cls.build_airbot_mmk2(args, img_size, tokenizer, repo_id="RoboCOIN/Airbot_MMK2_stack_cup", max_samples=half)
        return build_pretrain_mix_dataloader(
            [ego_loader.dataset, airbot_loader.dataset],
            batch_size=args.batch_size,
            max_samples=args.max_samples,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
