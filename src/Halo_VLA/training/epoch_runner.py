"""Single-epoch training execution with gradient accumulation, clipping, and visualizations."""

from __future__ import annotations

import argparse
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from Halo_VLA.training.ddp_session import DDPSession
from Halo_VLA.training.training_logger import TrainingLogger
from Halo_VLA.training.training_visualization import generate_training_visualization


@dataclass
class EpochRunnerConfig:
    """Immutable runtime dependencies shared across training epochs."""

    session: DDPSession
    device: torch.device
    amp_dtype: torch.dtype | None
    use_amp: bool
    accumulate_steps: int
    grad_clip: float
    checkpoint_dir: Path
    dataset_label: str
    args: argparse.Namespace
    calibration_cache: Any = None
    gpu_monitor: Any = None
    temporal_curriculum: Any = None
    total_epochs: int = 1
    eval_every_steps: int = 0
    val_callback: Any = None


_FUTURE_CURRICULUM_KEYS = (
    "future_frames",
    "future_geometry",
    "future_valid",
    "future_dino_targets",
    "future_depth_residual",
    "future_optical_flow",
    "future_ego_motion",
    "future_all_camera_ego_motion",
)


class EpochRunner:
    """Executes one training epoch over a data loader and returns averaged losses."""

    def __init__(self, config: EpochRunnerConfig, records: TrainingLogger) -> None:
        self._config = config
        self._records = records
        self._curriculum_rng = random.Random(getattr(config.args, "seed", None) or 0)
        self._last_curriculum_phase: str | None = None

    def _apply_temporal_curriculum(self, batch: dict, epoch: int, batch_index: int, total_batches: int) -> dict:
        """Slice cached future tensors according to the active TemporalCurriculum phase."""
        curriculum = self._config.temporal_curriculum
        if curriculum is None or "future_frames" not in batch:
            return batch
        progress = ((epoch - 1) + (batch_index - 1) / max(1, total_batches)) / max(1, self._config.total_epochs)
        phase = curriculum.phase_name_for_progress(progress)
        if phase != self._last_curriculum_phase:
            logger.info("TemporalCurriculum phase -> {} (epoch={}, step={}/{}, progress={:.3f})", phase, epoch, batch_index, total_batches, progress)
            self._last_curriculum_phase = phase
        full_frames = int(batch["future_frames"].size(1))
        indices = curriculum.select_future_indices(progress, full_frames, rng=self._curriculum_rng)
        if indices == list(range(full_frames)):
            return batch
        idx_tensor = torch.tensor(indices, device=batch["future_frames"].device, dtype=torch.long)
        sliced = dict(batch)
        for key in _FUTURE_CURRICULUM_KEYS:
            value = sliced.get(key)
            if torch.is_tensor(value) and value.dim() >= 2 and value.size(1) == full_frames:
                sliced[key] = value.index_select(1, idx_tensor)
        return sliced

    def run_epoch(
        self,
        epoch: int,
        global_step: int,
        train_loader,
        *,
        model: nn.Module,
        dual: nn.Module | None,
        train_step: nn.Module,
        trainable_params: list[nn.Parameter],
        optimizer: Optimizer,
        scheduler: LRScheduler,
        scaler: GradScaler,
        tokenizer,
        ema=None,
    ) -> tuple[int, dict[str, float], dict | None]:
        """Run one epoch of forward/backward micro-steps and optimizer updates.

        Returns:
            ``(updated_global_step, epoch_loss_averages, last_batch)``.
        """
        cfg = self._config
        cfg.session.set_epoch(train_loader, epoch)
        loss_totals = dict.fromkeys(
            ("lang", "act", "vis", "total", "rgb", "dino", "depth", "depth_residual", "normal", "optical_flow"),
            0.0,
        )
        micro_step_count = 0
        epoch_start_s = time.time()
        last_batch = None
        optimizer.zero_grad()
        mon = cfg.gpu_monitor

        def _phase(name: str):
            return mon.phase(name) if mon is not None else nullcontext()

        loader_iter = iter(train_loader)
        total_batches = len(train_loader)
        batch_index = 0
        while True:
            with _phase("dataloader_wait"):
                try:
                    raw_batch = next(loader_iter)
                except StopIteration:
                    break
            batch_index += 1
            with _phase("h2d_transfer"):
                batch = self._move_batch_to_device(raw_batch)
                batch = self._apply_temporal_curriculum(batch, epoch, batch_index, total_batches)
            last_batch = batch
            if batch_index == 1 and epoch == 1:
                self._records.first_sample(batch, tokenizer)

            is_update_step = (
                batch_index % cfg.accumulate_steps == 0 or batch_index == total_batches
            )
            with _phase("forward_backward"):
                step_output = self._run_micro_step(
                    train_step, batch, scaler, is_update_step=is_update_step
                )
            micro_step_count += 1
            for name in ("lang", "act", "vis", "total"):
                val_t = getattr(step_output, name)
                if torch.is_tensor(val_t):
                    val_t = val_t.detach().float()
                    loss_totals[name] = val_t if not torch.is_tensor(loss_totals[name]) and loss_totals[name] == 0.0 else loss_totals[name] + val_t
                else:
                    loss_totals[name] += float(val_t)
            for name, val in self._records.extract_world_model_losses(getattr(step_output, "vis_sub", {})).items():
                loss_totals[name] += val

            if not is_update_step:
                continue

            with _phase("optimizer_step"):
                did_step, grad_norm = self._apply_optimizer_step(
                    model=model,
                    trainable_params=trainable_params,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    dual=dual,
                    step_output=step_output,
                    next_global_step=global_step + 1,
                )
            if not did_step:
                continue

            global_step += 1
            if dual is not None:
                dual.set_training_step(global_step)
            if ema is not None:
                ema.update(dual if dual is not None else model)

            self._records.step(
                epoch,
                batch_index,
                total_batches,
                global_step,
                step_output,
                optimizer.param_groups[0]["lr"],
                batch["images"],
                grad_norm=grad_norm,
            )
            if (
                cfg.val_callback is not None
                and cfg.eval_every_steps > 0
                and global_step % cfg.eval_every_steps == 0
            ):
                with _phase("viz_eval_checkpoint"):
                    cfg.val_callback(global_step, epoch)
            with _phase("viz_eval_checkpoint"):
                self._maybe_render_step_viz(
                    model=model,
                    batch=batch,
                    tokenizer=tokenizer,
                    global_step=global_step,
                    epoch=epoch,
                )

        epoch_averages = {
            name: cfg.session.mean(
                (float(total.item()) if torch.is_tensor(total) else float(total))
                / max(micro_step_count, 1)
            )
            for name, total in loss_totals.items()
        }
        self._records.epoch(
            epoch, time.time() - epoch_start_s, micro_step_count, global_step, epoch_averages
        )
        return global_step, epoch_averages, last_batch

    def _move_batch_to_device(self, batch: dict) -> dict:
        if self._config.calibration_cache is not None:
            batch = self._config.calibration_cache.attach_to_batch(batch)
        device = self._config.device
        return {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def _run_micro_step(
        self,
        train_step: nn.Module,
        batch: dict,
        scaler: GradScaler,
        *,
        is_update_step: bool,
    ):
        cfg = self._config
        sync_ctx = (
            train_step.no_sync()
            if cfg.session.distributed and not is_update_step
            else nullcontext()
        )
        with sync_ctx:
            with autocast(cfg.device.type, dtype=cfg.amp_dtype, enabled=cfg.use_amp):
                step_output = train_step(batch)
            scaler.scale(step_output.total / cfg.accumulate_steps).backward()
        return step_output

    def _apply_optimizer_step(
        self,
        *,
        model: nn.Module,
        trainable_params: list[nn.Parameter],
        optimizer: Optimizer,
        scheduler: LRScheduler,
        scaler: GradScaler,
        dual: nn.Module | None,
        step_output,
        next_global_step: int,
    ) -> tuple[bool, float | None]:
        grad_clip = self._config.grad_clip
        grad_norm_val: float | None = None
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            if not torch.isfinite(grad_norm):
                # Skip updating weights/AdamW moments when any gradient is NaN or inf.
                logger.warning(
                    "non-finite gradient norm at step {} (loss lang={:.4g} act={:.4g} vis={:.4g}); "
                    "skipping this update",
                    next_global_step,
                    step_output.lang.item(),
                    step_output.act.item(),
                    step_output.vis.item(),
                )
                optimizer.zero_grad()
                scaler.update()
                return False, None
            if next_global_step % max(1, self._records.log_every) == 0:
                grad_norm_val = float(grad_norm.item())

        if dual is not None:
            dual.mask_frozen_gradients()
        if next_global_step % max(1, self._records.log_every) == 0:
            self._records.log_module_grad_norms(dual if dual is not None else model, next_global_step)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()
        return True, grad_norm_val

    def _maybe_render_step_viz(
        self,
        *,
        model: nn.Module,
        batch: dict,
        tokenizer,
        global_step: int,
        epoch: int,
    ) -> None:
        cfg = self._config
        args = cfg.args
        if args.vis_every <= 0 or global_step % args.vis_every != 0 or not cfg.session.is_main:
            return
        generate_training_visualization(
            model=model,
            batch=batch,
            tokenizer=tokenizer,
            device=cfg.device,
            output_dir=cfg.checkpoint_dir,
            global_step=global_step,
            epoch=epoch,
            max_videos=args.vis_max_videos,
            pace=args.vis_pace,
            diffusion_steps=args.vis_diffusion_steps,
            generate_text=getattr(args, "vis_generate_text", True),
            dataset=cfg.dataset_label,
        )
