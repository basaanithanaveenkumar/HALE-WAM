"""Training dataloaders selectable by ``--dataset`` (EO-Data1.5M, DROID, AIRoA MoMa, language)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from hale_core.registry import NamedRegistry
import torch
from torch.utils.data import DataLoader

from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.data.datasets.airoa_moma_dataset import build_airoa_moma_dataloader
from Halo_VLA.data.datasets.droid_dataset import build_droid_dataloader
from Halo_VLA.data.datasets.eo_dataset import build_eo_dataloader
from Halo_VLA.data.datasets.hf_streaming import (
    build_egocentric_streaming_dataloader,
    build_hf_streaming_dataloader,
    build_libero_streaming_dataloader,
)
from Halo_VLA.data.datasets.hf_streaming.airbot_mmk2_dataset import build_airbot_mmk2_dataloader
from Halo_VLA.data.datasets.hf_streaming.pretrain_mix_dataset import build_pretrain_mix_dataloader
from Halo_VLA.data.datasets.language_dataset import build_language_dataloader
from Halo_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader

#: ``--dataset`` -> builder ``(args, img_size, tokenizer) -> DataLoader``.
TRAIN_DATALOADERS = NamedRegistry("training dataset")


@TRAIN_DATALOADERS.register_module(name="eo")
def _build_eo_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """EO-Data1.5M from the Hugging Face Hub (``--subset``)."""
    return build_eo_dataloader(
        subset=args.subset,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_predict_frames=args.num_predict_frames,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
        prompt_template=getattr(args, "prompt_template", "auto"),
        llm_backbone=getattr(args, "llm_backbone", None),
    )
def _build_droid_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """DROID in LeRobot format from ``--droid_data_root``."""
    if not args.droid_data_root:
        raise HaloVLAConfigError("--droid_data_root is required when --dataset droid")
    return build_droid_dataloader(
        data_root=args.droid_data_root,
        batch_size=args.batch_size,
        num_workers=args.moma_num_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        max_action_len=args.moma_max_action_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        camera=args.droid_camera,
        normalize=args.droid_normalize,
        frame_cache_dir=args.droid_frame_cache_dir,
        # labels only when the world model predicts geometry: an RGB run must not pay for them
        geometry_cache_dir=args.droid_geometry_cache_dir if _geometry_targets(args) else None,
        geometry_teacher=args.droid_geometry_teacher,
        geometry_tile_scale=args.droid_geometry_tile_scale,
        all_moments=args.droid_all_moments,
        num_sample_frames=args.moma_num_frames,
        # the world model counts every camera's frames; each sample carries this many per camera
        num_predict_frames=args.num_predict_frames // (len(args.droid_cameras) if args.droid_cameras else 1),
        cameras=tuple(args.droid_cameras) if args.droid_cameras else None,
        consistency=consistency_data_ready(args),
        frame_stride=args.moma_frame_stride,
        action_horizon=args.action_chunk_size,
        action_tokens=args.action_decoding != "flow",
        action_token_bins=args.action_token_bins,
        action_token_steps=args.action_token_steps or args.action_chunk_size,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
        prompt_template=getattr(args, "prompt_template", "auto"),
        llm_backbone=getattr(args, "llm_backbone", None),
    )


@TRAIN_DATALOADERS.register_module(name="moma")
def _build_moma_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """AIRoA MoMa from a local clone at ``--moma_data_root``."""
    if not args.moma_data_root:
        raise HaloVLAConfigError("--moma_data_root is required when --dataset moma")
    moma_workers = args.moma_num_workers
    return build_airoa_moma_dataloader(
        data_root=args.moma_data_root,
        batch_size=args.batch_size,
        num_workers=moma_workers,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        max_action_len=args.moma_max_action_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_sample_frames=args.moma_num_frames,
        num_predict_frames=args.num_predict_frames,
        frame_stride=args.moma_frame_stride,
        camera=args.moma_camera,
        shuffle=True,
        max_samples=args.max_samples,
        tokenizer=tokenizer,
        prompt_template=getattr(args, "prompt_template", "auto"),
        llm_backbone=getattr(args, "llm_backbone", None),
    )


@TRAIN_DATALOADERS.register_module(name="hf_stream")
def _build_hf_stream_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """Per-robot & LIBERO streaming dataset on Hugging Face Hub."""
    if getattr(args, "val_fraction", 0.0) > 0:
        raise HaloVLAConfigError("hf_stream is a streaming IterableDataset and does not support val_fraction > 0")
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


@TRAIN_DATALOADERS.register_module(name="libero")
def _build_libero_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """All LIBERO benchmark suites streamed directly from Hugging Face Hub."""
    if getattr(args, "val_fraction", 0.0) > 0:
        raise HaloVLAConfigError("libero is a streaming IterableDataset and does not support val_fraction > 0")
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


def _horizon_arg(args: argparse.Namespace, name: str) -> float | None:
    value = getattr(args, name, None)
    return float(value) if value is not None and value > 0 else None


@TRAIN_DATALOADERS.register_module(name="egocentric")
def _build_egocentric_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """Streaming human egocentric hand dataset (default: arete-robotics/egocentric-10k-actions-sample)."""
    if getattr(args, "val_fraction", 0.0) > 0:
        raise HaloVLAConfigError("egocentric is a streaming IterableDataset and does not support val_fraction > 0")
    return build_egocentric_streaming_dataloader(
        repo_id=getattr(args, "hf_repo_id", None),
        egocentric_config=getattr(args, "egocentric_config", "default"),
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
        prediction_horizon_seconds=_horizon_arg(args, "prediction_horizon_seconds"),
        history_horizon_seconds=_horizon_arg(args, "history_horizon_seconds"),
        stride_horizon_seconds=_horizon_arg(args, "stride_horizon_seconds"),
        action_horizon=args.action_chunk_size,
        all_moments=args.droid_all_moments,
        max_samples=args.max_samples,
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


@TRAIN_DATALOADERS.register_module(name="simulation_bc")
def _build_simulation_bc_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """Behavior Cloning demonstrations generated directly from MuJoCo simulation."""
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
        prediction_horizon_seconds=_horizon_arg(args, "prediction_horizon_seconds"),
        history_horizon_seconds=_horizon_arg(args, "history_horizon_seconds"),
        stride_horizon_seconds=_horizon_arg(args, "stride_horizon_seconds"),
        action_horizon=args.action_chunk_size,
        max_samples=args.max_samples,
        max_episodes=getattr(args, "max_episodes", None),
        action_tokens=args.action_decoding != "flow",
        action_token_bins=args.action_token_bins,
        action_token_steps=args.action_token_steps or args.action_chunk_size,
        camera_source=getattr(args, "camera_source", "auto"),
        cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
        predict_cameras=(
            tuple(args.sim_predict_cameras)
            if getattr(args, "sim_predict_cameras", None)
            else None
        ),
        task_kind=getattr(args, "sim_task", "transfer"),
        num_tasks=getattr(args, "sim_num_tasks", 50),
        prompt_template=getattr(args, "prompt_template", "auto"),
        system_prompt=getattr(args, "system_prompt", None),
        llm_backbone=getattr(args, "llm_backbone", None),
    )


@TRAIN_DATALOADERS.register_module(name="language")
def _build_language_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """A text dataset (TinyStories by default): the model reads text and dreams the next chunks."""
    return build_language_dataloader(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tokenizer=tokenizer,
        dataset_name=args.language_dataset,
        text_column=args.language_text_column,
        split=args.language_split,
        streaming=args.language_streaming,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        words_per_frame=args.language_words_per_frame,
        num_context_chunks=args.language_context_chunks,
        num_predict_frames=args.num_predict_frames,
        max_samples=args.max_samples,
        shuffle=True,
    )


def _geometry_targets(args: argparse.Namespace) -> list[str]:
    """The depth/normal targets of an enabled world model; empty for RGB only or no world model."""
    if not getattr(args, "model_overrides", {}).get("enable_visual_dit", True):
        return []
    return [t for t in getattr(args, "world_model_targets", ["rgb"]) if t not in ("rgb", "dino")]


def consistency_data_ready(args: argparse.Namespace) -> bool:
    """True when ``--consistency_enabled`` and depth + kinematics exist for alignment."""
    if not getattr(args, "consistency_enabled", True):
        return False
    if "depth" not in _geometry_targets(args):
        return False
    if getattr(args, "dataset", None) == "simulation_bc":
        return True
    if getattr(args, "dataset", None) != "droid" or getattr(args, "droid_geometry_teacher", None) != "sim":
        return False
    root = getattr(args, "droid_data_root", None)
    if not root:
        return False
    meta = Path(root) / "meta"
    return (meta / "kinematics.npz").is_file() and (meta / "cameras.json").is_file()


@TRAIN_DATALOADERS.register_module(name="airbot_mmk2")
def _build_airbot_mmk2_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """RoboCOIN/Airbot_MMK2_stack_cup streaming dataset (Apache-2.0, 36-DoF)."""
    repo_id = getattr(args, "hf_repo_id", None) or "RoboCOIN/Airbot_MMK2_stack_cup"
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
        prediction_horizon_seconds=_horizon_arg(args, "prediction_horizon_seconds"),
        history_horizon_seconds=_horizon_arg(args, "history_horizon_seconds"),
        stride_horizon_seconds=_horizon_arg(args, "stride_horizon_seconds"),
        action_horizon=args.action_chunk_size,
        max_samples=args.max_samples,
        max_episodes=getattr(args, "max_episodes", None),
        prompt_template=getattr(args, "prompt_template", "auto"),
        system_prompt=getattr(args, "system_prompt", None),
        llm_backbone=getattr(args, "llm_backbone", None),
    )


@TRAIN_DATALOADERS.register_module(name="pretrain_mix")
def _build_pretrain_mix_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """Interleaved mixture of human egocentric + RoboCOIN/Airbot_MMK2_stack_cup."""
    half = (args.max_samples // 2) if args.max_samples is not None else None
    ego_loader = build_egocentric_streaming_dataloader(
        repo_id=getattr(args, "hf_repo_id", None) or "arete-robotics/egocentric-10k-actions-sample",
        egocentric_config=getattr(args, "egocentric_config", "default"),
        batch_size=args.batch_size,
        num_workers=0,
        tokenizer=tokenizer,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_sample_frames=args.moma_num_frames,
        num_predict_frames=args.num_predict_frames,
        frame_stride=args.moma_frame_stride,
        prediction_horizon_seconds=_horizon_arg(args, "prediction_horizon_seconds"),
        history_horizon_seconds=_horizon_arg(args, "history_horizon_seconds"),
        stride_horizon_seconds=_horizon_arg(args, "stride_horizon_seconds"),
        action_horizon=args.action_chunk_size,
        all_moments=args.droid_all_moments,
        max_samples=half,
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
    airbot_loader = build_airbot_mmk2_dataloader(
        batch_size=args.batch_size,
        tokenizer=tokenizer,
        img_size=img_size,
        max_seq_len=args.max_seq_len,
        action_dim=args.action_dim,
        state_dim=args.state_dim,
        num_sample_frames=args.moma_num_frames,
        num_predict_frames=args.num_predict_frames,
        frame_stride=args.moma_frame_stride,
        prediction_horizon_seconds=_horizon_arg(args, "prediction_horizon_seconds"),
        history_horizon_seconds=_horizon_arg(args, "history_horizon_seconds"),
        stride_horizon_seconds=_horizon_arg(args, "stride_horizon_seconds"),
        action_horizon=args.action_chunk_size,
        max_samples=half,
        max_episodes=getattr(args, "max_episodes", None),
        prompt_template=getattr(args, "prompt_template", "auto"),
        system_prompt=getattr(args, "system_prompt", None),
        llm_backbone=getattr(args, "llm_backbone", None),
    )
    return build_pretrain_mix_dataloader(
        [ego_loader.dataset, airbot_loader.dataset],
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _check_geometry_labels(args: argparse.Namespace) -> None:
    """Depth and normal targets need teacher, simulator, or offline DA3 cache geometry labels."""
    geometry = _geometry_targets(args)
    if not geometry:
        return
    if args.dataset in ("simulation_bc", "airbot_mmk2", "egocentric", "pretrain_mix"):
        return
    if args.dataset != "droid" or not args.droid_geometry_cache_dir:
        raise HaloVLAConfigError(
            f"the world model predicts {geometry}, which needs teacher labels: use --dataset simulation_bc, "
            "airbot_mmk2, egocentric, pretrain_mix, or --dataset droid with --droid_geometry_cache_dir, "
            "or predict RGB only with --world_model_targets rgb (model.world_model.targets: [rgb])"
        )


def build_train_dataloader(args: argparse.Namespace, img_size: int, tokenizer: Any = None) -> DataLoader:
    """The training loader for ``args.dataset``.

    Args:
        args: parsed ``scripts/train.py`` arguments.
        img_size: model input resolution.
        tokenizer: the pretrained LLM's tokenizer, or ``None`` for the datasets' default.

    Raises:
        HaloVLAConfigError: for an unregistered dataset or a missing data root.
    """
    if args.dataset not in TRAIN_DATALOADERS:
        raise HaloVLAConfigError(f"unknown --dataset {args.dataset!r}; choose one of {list(TRAIN_DATALOADERS)}")
    _check_geometry_labels(args)
    return TRAIN_DATALOADERS.get(args.dataset)(args, img_size, tokenizer)
