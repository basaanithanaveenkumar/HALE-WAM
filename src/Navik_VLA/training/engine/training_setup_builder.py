"""Builds optional EMA, GPU monitor, calibration cache, curriculum, and epoch visualizer."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from loguru import logger
from torch import nn

from Navik_VLA.data.camera import SessionCalibrationCache
from Navik_VLA.logging_utils.gpu_utilization_monitor import GpuUtilizationMonitor
from Navik_VLA.training.model_ema import ModelEMA
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer


class TrainingSetupBuilder:
    """Constructs runtime support objects used by :func:`train_lean`."""

    @staticmethod
    def build_ema(
        args: argparse.Namespace,
        network: nn.Module,
        trainable_params: list[nn.Parameter],
        device: torch.device,
    ) -> ModelEMA | None:
        """Create optional :class:`ModelEMA`, offloading large full-FT shadows to CPU."""
        ema_decay = float(getattr(args, "ema_decay", 0.999))
        if ema_decay <= 0.0:
            return None
        num_trainable = sum(param.numel() for param in trainable_params)
        ema_device = "cpu" if (device.type == "cuda" and num_trainable > 300_000_000) else None
        ema = ModelEMA(network, decay=ema_decay, device=ema_device)
        if ema_device is not None:
            logger.info("ModelEMA shadow offloaded to {} for {:,} trainable params", ema_device, num_trainable)
        return ema

    @staticmethod
    def build_gpu_monitor(args: argparse.Namespace, is_main: bool, device: torch.device) -> GpuUtilizationMonitor | None:
        """Start NVML GPU utilization monitoring on main rank when enabled."""
        if not (is_main and getattr(args, "gpu_monitor", False)):
            return None
        return GpuUtilizationMonitor(
            device=device,
            gap_threshold_pct=float(getattr(args, "gpu_gap_threshold", 20.0)),
        ).start()

    @staticmethod
    def build_epoch_visualizer(args: argparse.Namespace) -> EpochVisualizer:
        """Instantiate :class:`EpochVisualizer` using CLI horizon and camera options."""
        return EpochVisualizer(
            generate_text=getattr(args, "vis_generate_text", True),
            sim_task=getattr(args, "sim_task", "transfer"),
            sim_num_tasks=getattr(args, "sim_num_tasks", 50),
            prediction_horizon_seconds=float(getattr(args, "prediction_horizon_seconds", None) or 3.0),
            history_horizon_seconds=float(getattr(args, "history_horizon_seconds", None) or 1.0),
            num_sample_frames=int(getattr(args, "moma_num_frames", 3) or 3),
            sim_cameras=tuple(getattr(args, "sim_cameras", ("overhead_cam",))),
            gripper_init_offset=tuple(getattr(args, "vis_gripper_init_offset", (0.0, 0.0, 0.0))),
        )

    @staticmethod
    def maybe_capture_baseline(
        epoch_viz: EpochVisualizer,
        args: argparse.Namespace,
        *,
        is_main: bool,
        dual: nn.Module | None,
        model: nn.Module,
        tokenizer,
        device: torch.device,
        config,
        amp_dtype: torch.dtype | None,
        stage_label: str,
        checkpoint_dir: Path,
        gpu_monitor: GpuUtilizationMonitor | None,
    ) -> None:
        """Capture Epoch-0 baseline rollout and record before-pretrain stage frames."""
        should_capture = (
            (getattr(args, "vis_every_epoch", True) or getattr(args, "vis_after_training", False))
            and getattr(args, "vis_rollout_task", True)
            and is_main
            and dual is None
        )
        if not should_capture:
            return
        ctx = gpu_monitor.phase("viz_eval_checkpoint") if gpu_monitor is not None else nullcontext()
        with ctx:
            epoch_viz.capture_baseline(
                model=model,
                tokenizer=tokenizer,
                device=device,
                model_name=getattr(config, "llm_backbone", None) or "HALE-WAM",
                amp_dtype=amp_dtype,
            )
            if stage_label == "PRETRAIN" and getattr(epoch_viz, "_baseline_recording", None) is not None:
                from Navik_VLA.visualization.rollout.stage_progression_film import (
                    StageProgressionFilm,
                )

                StageProgressionFilm.record_stage(
                    checkpoint_dir / "before_pretrain",
                    "before_pretrain",
                    epoch_viz._baseline_recording.frames,
                )

    @staticmethod
    def build_calibration_cache(
        args: argparse.Namespace,
        source_dataset,
        dataset_label: str,
        config,
        device: torch.device,
        gpu_monitor: GpuUtilizationMonitor | None,
    ) -> SessionCalibrationCache | None:
        """Precalibrate egocentric frames with GeoCalib when native intrinsics are absent."""
        camera_source = getattr(args, "camera_source", "auto")
        if (
            args.dataset != "egocentric"
            or camera_source == "none"
            or getattr(source_dataset, "run_geocalib_in_workers", True)
        ):
            return None
        if hasattr(source_dataset, "has_dataset_intrinsics") and source_dataset.has_dataset_intrinsics():
            logger.info(
                "Dataset {} provides per-frame observation.intrinsics; skipping GeoCalib precalibration",
                dataset_label,
            )
            return None
        ctx = gpu_monitor.phase("cache_precompute") if gpu_monitor is not None else nullcontext()
        with ctx:
            cache = SessionCalibrationCache(
                weights=getattr(args, "geocalib_weights", "pinhole"),
                device=device,
                img_mean=tuple(getattr(config, "img_mean", (0.485, 0.456, 0.406))),
                img_std=tuple(getattr(config, "img_std", (0.229, 0.224, 0.225))),
                img_size=config.img_size,
            )
            cache.precalibrate_dataset(source_dataset, release_after=True)
            return cache

    @staticmethod
    def build_temporal_curriculum(args: argparse.Namespace):
        """Instantiate :class:`TemporalCurriculum` when configured and enabled."""
        tc_cfg = getattr(args, "temporal_curriculum", None)
        if tc_cfg is None or not getattr(tc_cfg, "enabled", False):
            return None
        from Navik_VLA.data.datasets.temporal_curriculum import TemporalCurriculum

        curriculum = TemporalCurriculum(tc_cfg)
        logger.info(
            "TemporalCurriculum enabled: short_frames={} warmup={:.2f} cooldown={:.2f} eval_dt={}",
            tc_cfg.short_horizon_frames,
            tc_cfg.warmup_fraction,
            tc_cfg.cooldown_fraction,
            tc_cfg.eval_dt_seconds,
        )
        return curriculum
