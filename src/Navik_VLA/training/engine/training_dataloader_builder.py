"""Builds sharded training/validation dataloaders and the single-step DDP module."""

from __future__ import annotations

import argparse

import torch
from loguru import logger
from torch import nn

from Navik_VLA.training.consistency_builder import build_consistency_term
from Navik_VLA.training.ddp_session import DDPSession
from Navik_VLA.training.dual_system_step import DualSystemTrainingStep
from Navik_VLA.training.train_dataloaders import build_train_dataloader
from Navik_VLA.training.training_step import NavikVLATrainingStep
from Navik_VLA.training.validation_split import split_validation
from Navik_VLA.training.webdataset_cli import WebDatasetCliOptions


class TrainingDataloaderBuilder:
    """Prepares dataset labels, stage tags, train/val dataloaders, and training step modules."""

    @staticmethod
    def dataset_label(dataset, args: argparse.Namespace) -> str:
        """Return a human-readable dataset name for visualization headers."""
        for attr in ("repo_id", "dataset_name"):
            value = getattr(dataset, attr, None)
            if isinstance(value, str) and value:
                return value
        return str(getattr(args, "dataset", "") or "")

    @staticmethod
    def stage_label(args: argparse.Namespace) -> str:
        """Return the training stage tag shown on per-epoch rollout films."""
        if args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix"):
            return "PRETRAIN"
        if args.dataset == "simulation_bc":
            return "MIDTRAIN"
        return getattr(args, "hf_stage", "train").upper()

    @classmethod
    def _build_streaming_split(
        cls,
        args: argparse.Namespace,
        img_size: int,
        tokenizer,
        *,
        loader_fn=None,
    ):
        from Navik_VLA.data.datasets.episode_split import EpisodeSplit

        build_fn = loader_fn or build_train_dataloader
        train_split = EpisodeSplit("train", float(args.val_fraction), int(args.val_seed))
        val_split = EpisodeSplit("val", float(args.val_fraction), int(args.val_seed))
        saved_val_fraction = args.val_fraction
        args.val_fraction = 0.0
        try:
            train_loader = build_fn(args, img_size, tokenizer)
            val_loader = build_fn(args, img_size, tokenizer)
        finally:
            args.val_fraction = saved_val_fraction
        for ds_obj in getattr(train_loader.dataset, "datasets", [train_loader.dataset]):
            ds_obj.episode_split = train_split
        for ds_obj in getattr(val_loader.dataset, "datasets", [val_loader.dataset]):
            ds_obj.episode_split = val_split
        logger.info(
            "validation split: episode-disjoint {} (val_fraction={}, seed={})",
            args.dataset,
            args.val_fraction,
            args.val_seed,
        )
        return train_loader, val_loader

    @staticmethod
    def _build_sim_bc_val_loader(args: argparse.Namespace, img_size: int, tokenizer):
        from Navik_VLA.data.datasets.simulation_bc_dataset import build_simulation_bc_dataloader

        val_samples = max(1, int((args.max_samples or 100) * args.val_fraction))

        def _horizon_arg(name: str) -> float | None:
            value = getattr(args, name, None)
            return float(value) if value is not None and value > 0 else None

        predict_cams = getattr(args, "sim_predict_cameras", None)
        val_loader = build_simulation_bc_dataloader(
            batch_size=args.batch_size,
            tokenizer=tokenizer,
            img_size=img_size,
            max_seq_len=args.max_seq_len,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            num_sample_frames=args.moma_num_frames,
            num_predict_frames=args.num_predict_frames,
            frame_stride=args.moma_frame_stride,
            prediction_horizon_seconds=_horizon_arg("prediction_horizon_seconds"),
            history_horizon_seconds=_horizon_arg("history_horizon_seconds"),
            stride_horizon_seconds=_horizon_arg("stride_horizon_seconds"),
            action_horizon=args.action_chunk_size,
            max_samples=val_samples,
            action_tokens=args.action_decoding != "flow",
            action_token_bins=args.action_token_bins,
            action_token_steps=args.action_token_steps or args.action_chunk_size,
            camera_source=getattr(args, "camera_source", "auto"),
            cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
            predict_cameras=tuple(predict_cams) if predict_cams else None,
            task_kind=getattr(args, "sim_task", "transfer"),
            num_tasks=getattr(args, "sim_num_tasks", 50),
            seed=args.val_seed + 10000,
            prompt_template=getattr(args, "prompt_template", "auto"),
            llm_backbone=getattr(args, "llm_backbone", None),
        )
        logger.info("validation split: simulation_bc disjoint seed={} ({} val samples)", args.val_seed + 10000, val_samples)
        return val_loader

    @classmethod
    def prepare_dataloaders(
        cls,
        args: argparse.Namespace,
        model: nn.Module,
        config,
        session: DDPSession,
        *,
        loader_fn=None,
        wds_options=None,
    ):
        """Build sharded training loader and optional validation loader."""
        build_fn = loader_fn or build_train_dataloader
        wds_cls = wds_options or WebDatasetCliOptions
        language = getattr(model, "language", None)
        tok = language.tokenizer if language else None
        is_streaming_split = args.val_fraction > 0 and args.dataset in ("egocentric", "airbot_mmk2", "pretrain_mix")
        val_loader = None
        if is_streaming_split:
            train_loader, val_loader = cls._build_streaming_split(args, config.img_size, tok, loader_fn=build_fn)
        else:
            train_loader = build_fn(args, config.img_size, tok)
        dataset_label = cls.dataset_label(train_loader.dataset, args)
        tokenizer = train_loader.dataset.tokenizer
        if args.val_fraction > 0 and not is_streaming_split:
            if args.dataset == "simulation_bc":
                val_loader = cls._build_sim_bc_val_loader(args, config.img_size, tokenizer)
            else:
                train_loader, val_loader = split_validation(train_loader, args.val_fraction, seed=args.val_seed)
                logger.info(
                    "validation split: {} train / {} val samples",
                    len(train_loader.dataset),
                    len(val_loader.dataset),
                )
        source_dataset = train_loader.dataset
        device = getattr(session, "device", torch.device("cpu"))
        train_loader = wds_cls.prepare_loader(train_loader, args, config=config, device=device, split="train")
        if val_loader is not None and args.webdataset:
            val_loader = wds_cls.prepare_loader(val_loader, args, config=config, device=device, split="val")
        train_loader = session.shard_loader(train_loader, shuffle=True)
        logger.info("Dataset size: {}  |  Batches per process: {}", len(train_loader.dataset), len(train_loader))
        return train_loader, val_loader, tokenizer, dataset_label, source_dataset

    @staticmethod
    def build_step_module(
        args: argparse.Namespace,
        config,
        device: torch.device,
        model: nn.Module,
        dual: nn.Module | None,
        global_step: int,
    ) -> nn.Module:
        """Create the single-step forward+loss module wrapped by DDP."""
        if dual is not None:
            dual.set_training_step(global_step)
            return DualSystemTrainingStep(dual)
        return NavikVLATrainingStep(
            model,
            consistency=build_consistency_term(args, config, device),
            action_loss_weight=args.action_loss_weight,
            visual_loss_weight=config.visual_loss_weight,
            ssim_weight=args.ssim_weight,
            temporal_weight=args.temporal_weight,
        )
