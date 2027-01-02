"""Builders for local/Hub non-streaming training dataloaders and geometry checks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.data.datasets.airoa_moma_dataset import build_airoa_moma_dataloader
from Navik_VLA.data.datasets.droid_dataset import build_droid_dataloader
from Navik_VLA.data.datasets.eo_dataset import build_eo_dataloader
from Navik_VLA.data.datasets.language_dataset import build_language_dataloader


class LocalDataloaderBuilder:
    """Constructs EO, DROID, AIRoA MoMa, and language dataloaders and validates geometry labels."""

    @staticmethod
    def geometry_targets(args: argparse.Namespace) -> list[str]:
        """Return depth/normal targets of an enabled world model, or empty list."""
        if not getattr(args, "model_overrides", {}).get("enable_visual_dit", True):
            return []
        return [t for t in getattr(args, "world_model_targets", ["rgb"]) if t not in ("rgb", "dino")]

    @classmethod
    def consistency_data_ready(cls, args: argparse.Namespace) -> bool:
        """True when ``--consistency_enabled`` and depth + kinematics exist for alignment."""
        if not getattr(args, "consistency_enabled", True):
            return False
        if "depth" not in cls.geometry_targets(args):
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

    @classmethod
    def check_geometry_labels(cls, args: argparse.Namespace) -> None:
        """Ensure depth/normal targets have teacher, simulator, or offline DA3 cache labels."""
        geometry = cls.geometry_targets(args)
        if not geometry:
            return
        if args.dataset in ("simulation_bc", "airbot_mmk2", "egocentric", "pretrain_mix"):
            return
        if args.dataset != "droid" or not args.droid_geometry_cache_dir:
            raise NavikVLAConfigError(
                f"the world model predicts {geometry}, which needs teacher labels: use --dataset simulation_bc, "
                "airbot_mmk2, egocentric, pretrain_mix, or --dataset droid with --droid_geometry_cache_dir, "
                "or predict RGB only with --world_model_targets rgb (model.world_model.targets: [rgb])"
            )

    @staticmethod
    def build_eo(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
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

    @classmethod
    def build_droid(cls, args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """DROID in LeRobot format from ``--droid_data_root``."""
        if not args.droid_data_root:
            raise NavikVLAConfigError("--droid_data_root is required when --dataset droid")
        num_cams = len(args.droid_cameras) if args.droid_cameras else 1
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
            geometry_cache_dir=args.droid_geometry_cache_dir if cls.geometry_targets(args) else None,
            geometry_teacher=args.droid_geometry_teacher,
            geometry_tile_scale=args.droid_geometry_tile_scale,
            all_moments=args.droid_all_moments,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames // num_cams,
            cameras=tuple(args.droid_cameras) if args.droid_cameras else None,
            consistency=cls.consistency_data_ready(args),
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

    @staticmethod
    def build_moma(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """AIRoA MoMa from a local clone at ``--moma_data_root``."""
        if not args.moma_data_root:
            raise NavikVLAConfigError("--moma_data_root is required when --dataset moma")
        return build_airoa_moma_dataloader(
            data_root=args.moma_data_root,
            batch_size=args.batch_size,
            num_workers=args.moma_num_workers,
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

    @staticmethod
    def build_language(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
        """A text dataset (TinyStories by default): reads text and dreams the next chunks."""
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
