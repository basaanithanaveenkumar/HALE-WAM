"""Post-training visualizations, attention rollout fallback, stage films, and GPU summary."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from loguru import logger
from torch import nn

from Navik_VLA.logging_utils.gpu_utilization_monitor import GpuUtilizationMonitor
from Navik_VLA.training.training_logger import TrainingLogger
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer


class TrainingSummaryWriter:
    """Writes end-of-training visualizations, stage progression films, and GPU monitor summaries."""

    @staticmethod
    def render_epoch_visuals(
        epoch_viz: EpochVisualizer,
        checkpoint_dir: Path,
        epoch: int,
        global_step: int,
        *,
        args: argparse.Namespace,
        model: nn.Module,
        dual: nn.Module | None,
        network: nn.Module,
        records: TrainingLogger,
        tokenizer,
        last_batch: dict | None,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        stage_label: str,
        dataset_label: str,
        source_dataset,
    ) -> None:
        """Render the full per-epoch visualization bundle and parameter/TPV summaries."""
        viz_model = model if dual is None else getattr(dual, "system2", None)
        records.epoch_params(epoch, network)
        if dual is None:
            records.epoch_tpv(epoch, model, last_batch)
        epoch_viz.render_epoch(
            checkpoint_dir,
            epoch,
            global_step,
            model=viz_model,
            tokenizer=tokenizer,
            batch=last_batch,
            device=device,
            pace=args.vis_pace,
            diffusion_steps=args.vis_diffusion_steps,
            quadrant=getattr(args, "vis_quadrant", True),
            rollout_model_view=getattr(args, "vis_rollout_model_view", True),
            world_model_action=getattr(args, "vis_world_model_action", True),
            rollout_task=getattr(args, "vis_rollout_task", True),
            attention_rollout=getattr(args, "vis_attention_rollout", True),
            amp_dtype=amp_dtype,
            stage_label=stage_label,
            dataset=dataset_label,
            train_dataset=source_dataset,
        )

    @classmethod
    def finalize(
        cls,
        *,
        args: argparse.Namespace,
        is_main: bool,
        checkpoint_dir: Path,
        epoch_viz: EpochVisualizer,
        model: nn.Module,
        dual: nn.Module | None,
        network: nn.Module,
        records: TrainingLogger,
        train_loader,
        tokenizer,
        last_batch: dict | None,
        global_step: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        stage_label: str,
        dataset_label: str,
        source_dataset,
        gpu_monitor: GpuUtilizationMonitor | None,
    ) -> None:
        """Emit post-training visualizations, stage progression film, and GPU gap summary."""
        phase_ctx = gpu_monitor.phase("viz_eval_checkpoint") if gpu_monitor is not None else nullcontext()
        if (
            getattr(args, "vis_after_training", False)
            and not getattr(args, "vis_every_epoch", True)
            and is_main
        ):
            if last_batch is None:
                last_batch = next(iter(train_loader), None)
            if last_batch is not None:
                with phase_ctx:
                    cls.render_epoch_visuals(
                        epoch_viz,
                        checkpoint_dir,
                        args.epochs,
                        global_step,
                        args=args,
                        model=model,
                        dual=dual,
                        network=network,
                        records=records,
                        tokenizer=tokenizer,
                        last_batch=last_batch,
                        device=device,
                        amp_dtype=amp_dtype,
                        stage_label=stage_label,
                        dataset_label=dataset_label,
                        source_dataset=source_dataset,
                    )

        if is_main and last_batch is not None:
            with phase_ctx:
                cls._maybe_render_attention_rollout(
                    checkpoint_dir=checkpoint_dir,
                    args=args,
                    epoch_viz=epoch_viz,
                    model=model,
                    dual=dual,
                    tokenizer=tokenizer,
                    last_batch=last_batch,
                    device=device,
                    stage_label=stage_label,
                    dataset_label=dataset_label,
                    amp_dtype=amp_dtype,
                )
                cls._compose_stage_film(checkpoint_dir, epoch_viz, stage_label)

        if gpu_monitor is not None:
            gpu_monitor.stop()
            gpu_monitor.log_summary(logger_fn=logger, title=getattr(args, "run_variant", None) or "HALE-WAM")
            gpu_monitor.save_json(checkpoint_dir / "gpu_utilization.json")
            gpu_monitor.log_tensorboard(records.writer, step=global_step)

    @staticmethod
    def _maybe_render_attention_rollout(
        *,
        checkpoint_dir: Path,
        args: argparse.Namespace,
        epoch_viz: EpochVisualizer,
        model: nn.Module,
        dual: nn.Module | None,
        tokenizer,
        last_batch: dict,
        device: torch.device,
        stage_label: str,
        dataset_label: str,
        amp_dtype: torch.dtype | None,
    ) -> None:
        viz_model = model if dual is None else getattr(dual, "system2", None)
        if (
            viz_model is None
            or not getattr(args, "vis_attention_rollout", True)
            or (checkpoint_dir / "attention_rollout.gif").is_file()
        ):
            return
        try:
            from Navik_VLA.visualization.attention_rollout_video import AttentionRolloutVideo

            use_inference_rollout = bool(epoch_viz.last_episode_frames) and (
                stage_label.upper() != "PRETRAIN" or str(dataset_label).startswith("simulation")
            )
            attn_frames = (
                epoch_viz.last_episode_frames
                if use_inference_rollout
                else (epoch_viz.last_dataset_episode_frames or epoch_viz.last_episode_frames or None)
            )
            attn_instruction = (
                epoch_viz.last_episode_instruction
                if use_inference_rollout
                else (epoch_viz.last_dataset_instruction or epoch_viz.last_episode_instruction or None)
            )
            AttentionRolloutVideo().render(
                checkpoint_dir,
                model=viz_model,
                tokenizer=tokenizer,
                batch=last_batch,
                device=device,
                stage_label=stage_label,
                dataset=dataset_label,
                amp_dtype=amp_dtype,
                episode_frames=attn_frames,
                instruction=attn_instruction,
            )
        except Exception as exc:
            logger.warning("AttentionRolloutVideo generation skipped: {}", exc)

    @staticmethod
    def _compose_stage_film(checkpoint_dir: Path, epoch_viz: EpochVisualizer, stage_label: str) -> None:
        try:
            from Navik_VLA.visualization.rollout.stage_progression_film import StageProgressionFilm

            if epoch_viz.last_episode_frames:
                StageProgressionFilm.record_stage(
                    checkpoint_dir,
                    f"after_{stage_label.lower()}",
                    epoch_viz.last_episode_frames,
                )
            StageProgressionFilm.compose_for_experiment(checkpoint_dir)
        except Exception as exc:
            logger.warning("StageProgressionFilm composition skipped: {}", exc)
