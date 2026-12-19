"""Single-epoch training execution with gradient accumulation, clipping, and visualizations."""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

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


class EpochRunner:
    """Executes one training epoch over a data loader and returns averaged losses."""

    def __init__(self, config: EpochRunnerConfig, records: TrainingLogger) -> None:
        self._config = config
        self._records = records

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
        loss_totals = dict.fromkeys(("lang", "act", "vis", "total"), 0.0)
        micro_step_count = 0
        epoch_start_s = time.time()
        last_batch = None
        optimizer.zero_grad()

        for batch_index, raw_batch in enumerate(train_loader, 1):
            batch = self._move_batch_to_device(raw_batch)
            last_batch = batch
            if batch_index == 1 and epoch == 1:
                self._records.first_sample(batch, tokenizer)

            is_update_step = (
                batch_index % cfg.accumulate_steps == 0 or batch_index == len(train_loader)
            )
            step_output = self._run_micro_step(
                train_step, batch, scaler, is_update_step=is_update_step
            )
            micro_step_count += 1
            for name in loss_totals:
                loss_totals[name] += getattr(step_output, name).item()

            if not is_update_step:
                continue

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
                len(train_loader),
                global_step,
                step_output,
                optimizer.param_groups[0]["lr"],
                batch["images"],
                grad_norm=grad_norm,
            )
            self._maybe_render_step_viz(
                model=model,
                batch=batch,
                tokenizer=tokenizer,
                global_step=global_step,
                epoch=epoch,
            )

        epoch_averages = {
            name: cfg.session.mean(total / max(micro_step_count, 1))
            for name, total in loss_totals.items()
        }
        self._records.epoch(
            epoch, time.time() - epoch_start_s, micro_step_count, global_step, epoch_averages
        )
        return global_step, epoch_averages, last_batch

    def _move_batch_to_device(self, batch: dict) -> dict:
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
