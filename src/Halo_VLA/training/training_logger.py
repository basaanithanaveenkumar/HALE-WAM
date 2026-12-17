"""Console and TensorBoard records of a training run."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from loguru import logger


class TrainingLogger:
    """Writes step, epoch and validation values. Only rank 0 opens a TensorBoard writer.

    Args:
        args: parsed training arguments (``log_every``, ``tensorboard_dir``, ...).
        is_main: True on rank 0.
    """

    LOSS_PARTS = ("loss_rgb_flow_mse", "loss_rgb_edge", "loss_rgb_ssim", "loss_rgb_temporal")

    def __init__(self, args: argparse.Namespace, is_main: bool) -> None:
        self.log_every = args.log_every
        self.image_every = args.tb_image_every
        self.is_main = is_main
        self.writer = None
        if args.tensorboard_dir and is_main:
            from torch.utils.tensorboard import SummaryWriter

            root = Path(args.tensorboard_dir) / (args.tb_run_name or datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.writer = SummaryWriter(log_dir=str(root))
            logger.info("TensorBoard log dir: {}  (tensorboard --logdir {})", root, root.parent)

    def first_sample(self, batch: dict, tokenizer) -> None:
        """Print one decoded sample, to check the prompt format at the start of a run."""
        if not self.is_main:
            return
        ids, mask = batch["input_ids"][0].cpu(), batch["attention_mask"][0].cpu()
        logger.info(
            "first sample: {} tokens, {} real\n{}",
            ids.numel(), int(mask.sum()), tokenizer.decode(ids, skip_special_tokens=False),
        )

    def step(
        self,
        epoch: int,
        step: int,
        batches: int,
        global_step: int,
        out,
        lr: float,
        images: torch.Tensor,
        *,
        grad_norm: float | None = None,
    ) -> None:
        """Record one optimizer step; ``out`` is the :class:`StepOutput` of its last micro-batch."""
        if not self.is_main:
            return

        def scalar(value) -> float:
            return float(value.detach()) if isinstance(value, torch.Tensor) else float(value)

        parts = {name: scalar(out.vis_sub.get(name, 0.0)) for name in self.LOSS_PARTS}
        if global_step % self.log_every == 0:
            logger.info(
                "Epoch {} | Step {}/{} | lang={:.4f} act={:.4f} vis={:.4f} "
                "(flow_mse={:.4f} perc={:.4f} ssim={:.4f} temp={:.4f}) total={:.4f} | lr={:.2e}",
                epoch, step, batches, scalar(out.lang), scalar(out.act), scalar(out.vis),
                *parts.values(), scalar(out.total), lr,
            )
            if "loss_geometry" in out.vis_sub:  # the world model predicts depth and/or normals
                names = ("loss_depth", "loss_depth_grad", "loss_depth_multiscale", "loss_normal",
                         "loss_normal_multiscale", "loss_consistency")
                logger.info(
                    "    geometry: depth={:.4f} depth_grad={:.4f} depth_ms={:.4f} normal={:.4f} "
                    "normal_ms={:.4f} consistency={:.4f}",
                    *(scalar(out.vis_sub[k]) for k in names),
                )
            if "loss_depth_action" in out.vis_sub:  # depth-action consistency (docs/depth_action_consistency.md)
                logger.info("    depth-action consistency: loss={:.4f} (cm^2, Huber)  weight={:.3f}",
                            scalar(out.vis_sub["loss_depth_action"]), scalar(out.vis_sub["depth_action_weight"]))
        if self.writer is None:
            return
        scalars = {"loss/lang": out.lang, "loss/action_flow": out.act, "loss/visual_dit": out.vis,
                   "loss/total": out.total,
                   **{(k if "/" in k else f"loss/{k}"): v for k, v in out.vis_sub.items()},
                   "optim/lr": lr, "epoch": epoch}
        if grad_norm is not None:
            scalars["optim/grad_norm"] = grad_norm
        for name, value in scalars.items():
            self.writer.add_scalar(name, scalar(value), global_step)
        if self.image_every > 0 and global_step % self.image_every == 0:
            frames = images[0, :8].detach().cpu()  # [N, 3, H, W] of the first sample
            frames = (frames - frames.min()) / (frames.max() - frames.min() + 1e-8)
            self.writer.add_images("train/input_frames", frames, global_step, dataformats="NCHW")

    def epoch(self, epoch: int, seconds: float, micro_steps: int, global_step: int, averages: dict[str, float]) -> None:
        """Summary of one epoch (averages over all ranks)."""
        logger.info(
            "=== Epoch {} done in {:.1f}s  micro-steps={}  opt-steps={}  | avg lang={:.4f}  act={:.4f}  "
            "vis={:.4f}  total={:.4f} ===",
            epoch, seconds, micro_steps, global_step,
            averages["lang"], averages["act"], averages["vis"], averages["total"],
        )
        if self.writer is not None:
            for name, value in averages.items():
                self.writer.add_scalar(f"epoch_avg/{name}", value, epoch)

    def epoch_tpv(self, epoch: int, model, batch: dict | None) -> None:
        """Log ``[Input RGB | TPV XY | TPV XZ | TPV YZ]`` once per epoch to TensorBoard."""
        if self.writer is None or model is None or batch is None:
            return
        from Halo_VLA.visualization.tpv_tensorboard import build_tpv_epoch_panel

        panel = build_tpv_epoch_panel(model, batch)
        if panel is not None:
            self.writer.add_image("epoch/tpv_planes", panel, epoch, dataformats="CHW")

    @torch.no_grad()
    def log_module_grad_norms(self, model: torch.nn.Module, global_step: int) -> None:
        """Log per-module gradient L2 norms on TensorBoard (called before ``zero_grad``)."""
        if self.writer is None or not self.is_main:
            return
        total_sq = 0.0
        for name, module in model.named_children():
            sq = 0.0
            has_grad = False
            for param in module.parameters():
                if param.grad is not None:
                    has_grad = True
                    sq += float(param.grad.detach().float().pow(2).sum().item())
            if has_grad:
                self.writer.add_scalar(f"grads/{name}_norm", sq ** 0.5, global_step)
                total_sq += sq
        self.writer.add_scalar("grads/total_norm", total_sq ** 0.5, global_step)

    @torch.no_grad()
    def epoch_params(self, epoch: int, model: torch.nn.Module) -> None:
        """Log per-module parameter L2 norms and trainable parameter counts once per epoch."""
        if self.writer is None or not self.is_main or model is None:
            return
        total_sq = 0.0
        total_trainable = 0
        for name, module in model.named_children():
            sq = 0.0
            trainable_count = 0
            for param in module.parameters():
                sq += float(param.detach().float().pow(2).sum().item())
                if param.requires_grad:
                    trainable_count += param.numel()
            self.writer.add_scalar(f"params/{name}_norm", sq ** 0.5, epoch)
            self.writer.add_scalar(f"params/{name}_trainable_m", trainable_count / 1e6, epoch)
            total_sq += sq
            total_trainable += trainable_count
        self.writer.add_scalar("params/total_norm", total_sq ** 0.5, epoch)
        self.writer.add_scalar("params/total_trainable_m", total_trainable / 1e6, epoch)

    def validation(self, epoch: int, metrics: dict[str, float]) -> None:
        logger.info("=== Epoch {} validation | {} ===", epoch,
                    "  ".join(f"{k.removeprefix('val/')}={v:.4f}" for k, v in metrics.items()))
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, epoch)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
