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
    WORLD_MODEL_TARGET_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("rgb", ("loss_rgb", "loss_rgb_flow_mse")),
        ("dino", ("loss_dino", "loss_dino_flow")),
        ("depth", ("loss_depth",)),
        ("depth_residual", ("loss_depth_residual",)),
        ("normal", ("loss_normal",)),
        ("optical_flow", ("loss_optical_flow",)),
    )

    @classmethod
    def extract_world_model_losses(cls, vis_sub: dict) -> dict[str, float]:
        """Extract all 6 per-target world-model scalar losses ``[rgb, dino, depth, depth_residual, normal, optical_flow]``."""
        out: dict[str, float] = {}
        for label, candidates in cls.WORLD_MODEL_TARGET_KEYS:
            val = 0.0
            for key in candidates:
                if key in vis_sub:
                    raw = vis_sub[key]
                    val = float(raw.detach()) if isinstance(raw, torch.Tensor) else float(raw)
                    break
            out[label] = val
        return out

    def __init__(self, args: argparse.Namespace, is_main: bool) -> None:
        self.log_every = args.log_every
        self.image_every = args.tb_image_every
        self.tpv_diagnostics = bool(getattr(args, "tb_tpv_diagnostics", False))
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

        # Gate console and TensorBoard scalar D2H syncs on log_every (>= 1).
        if global_step % max(1, int(self.log_every)) != 0:
            return
        parts = {name: scalar(out.vis_sub.get(name, 0.0)) for name in self.LOSS_PARTS}
        wm_targets = self.extract_world_model_losses(out.vis_sub)
        logger.info(
            "Epoch {} | Step {}/{} | lang={:.4f} act={:.4f} vis={:.4f} "
            "(flow_mse={:.4f} perc={:.4f} ssim={:.4f} temp={:.4f}) total={:.4f} | lr={:.2e}",
            epoch, step, batches, scalar(out.lang), scalar(out.act), scalar(out.vis),
            *parts.values(), scalar(out.total), lr,
        )
        psnr_suffix = (
            f" psnr={scalar(out.vis_sub['world_model/rgb_psnr']):.2f}dB"
            if "world_model/rgb_psnr" in out.vis_sub
            else ""
        )
        logger.info(
            "    world_model: rgb={:.4f} dino={:.4f} depth={:.4f} depth_residual={:.4f} "
            "normal={:.4f} optical_flow={:.4f}{}",
            wm_targets["rgb"], wm_targets["dino"], wm_targets["depth"],
            wm_targets["depth_residual"], wm_targets["normal"], wm_targets["optical_flow"],
            psnr_suffix,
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
        if "dysample/offset_norm" in out.vis_sub:
            logger.info(
                "    dysample: offset_norm={:.4f} offset_std={:.4f} scope_mean={:.4f}",
                scalar(out.vis_sub["dysample/offset_norm"]),
                scalar(out.vis_sub.get("dysample/offset_std", 0.0)),
                scalar(out.vis_sub.get("dysample/scope_mean", 0.0)),
            )
        if self.writer is None:
            return
        scalars = {"loss/lang": out.lang, "loss/action_flow": out.act, "loss/visual_dit": out.vis,
                   "loss/total": out.total,
                   **{f"world_model/{k}": v for k, v in wm_targets.items()},
                   **{f"loss/{k}": v for k, v in wm_targets.items()},
                   **{(k if "/" in k else f"loss/{k}"): v for k, v in out.vis_sub.items()},
                   "optim/lr": lr, "epoch": epoch}
        if grad_norm is not None:
            scalars["optim/grad_norm"] = grad_norm
        for name, value in scalars.items():
            if isinstance(value, torch.Tensor) and value.numel() != 1:
                continue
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
        wm_names = ("rgb", "dino", "depth", "depth_residual", "normal", "optical_flow")
        if all(k in averages for k in wm_names):
            logger.info(
                "    epoch_avg world_model: rgb={:.4f} dino={:.4f} depth={:.4f} "
                "depth_residual={:.4f} normal={:.4f} optical_flow={:.4f}",
                *(averages[k] for k in wm_names),
            )
        if self.writer is not None:
            for name, value in averages.items():
                self.writer.add_scalar(f"epoch_avg/{name}", value, epoch)

    def epoch_tpv(self, epoch: int, model, batch: dict | None) -> None:
        """Log encoder attention maps and TPV-only diagnostics once per epoch when enabled."""
        if not self.tpv_diagnostics or self.writer is None or model is None or batch is None:
            return
        from Navik_VLA.visualization.tpv_tensorboard import TpvTensorBoardLogger

        TpvTensorBoardLogger().log_epoch(self.writer, epoch, model, batch)

    def epoch_depth_action(
        self,
        epoch: int,
        model,
        consistency,
        batch: dict | None,
        *,
        device=None,
        amp_dtype=None,
    ) -> None:
        """Log depth-action consistency visual diagnostics and scalars after every epoch."""
        if (
            self.writer is None
            or not self.is_main
            or model is None
            or consistency is None
            or batch is None
        ):
            return
        try:
            from Navik_VLA.visualization.depth_action_tensorboard import DepthActionTensorBoardLogger

            DepthActionTensorBoardLogger().log_epoch(
                self.writer,
                epoch,
                model,
                consistency,
                batch,
                device=device,
                amp_dtype=amp_dtype,
            )
        except Exception as exc:
            logger.warning("depth-action TensorBoard logging skipped at epoch {}: {}", epoch, exc)

    @torch.no_grad()
    def log_module_grad_norms(
        self, model: torch.nn.Module, global_step: int, include_histograms: bool = False
    ) -> None:
        """Log Holo-Plane-JEPA-style per-parameter gradient norms and optional histograms."""
        if self.writer is None or not self.is_main:
            return
        named_grads = [
            (name.replace(".", "/"), param.grad.detach())
            for name, param in model.named_parameters()
            if param.grad is not None
        ]
        if not named_grads:
            return
        # Group by device so torch._foreach_norm + torch.stack works for multi-device models.
        by_device: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        for clean_name, grad in named_grads:
            by_device.setdefault(grad.device, []).append((clean_name, grad))
        for items in by_device.values():
            grads = [g for _, g in items]
            norms_gpu = torch.stack([n.float() for n in torch._foreach_norm(grads, 2.0)])
            norms_cpu = norms_gpu.cpu().tolist()
            for (clean_name, grad), norm_val in zip(items, norms_cpu):
                self.writer.add_scalar(f"grad_norm/{clean_name}", float(norm_val), global_step)
                if include_histograms:
                    self.writer.add_histogram(f"grads/{clean_name}", grad.float().cpu(), global_step)

    def log_config(self, config_path: str | Path | None = None, cfg: dict | None = None) -> None:
        """Log the resolved YAML configuration to TensorBoard (Holo-Plane-JEPA style)."""
        if self.writer is None or not self.is_main:
            return
        yaml_str = ""
        if config_path is not None and Path(config_path).is_file():
            yaml_str = Path(config_path).read_text(encoding="utf-8")
        elif cfg is not None:
            import yaml

            yaml_str = yaml.safe_dump(cfg, sort_keys=False)
        if yaml_str:
            self.writer.add_text("config/resolved_yaml", f"```yaml\n{yaml_str}\n```", global_step=0)

    @torch.no_grad()
    def epoch_params(
        self, epoch: int, model: torch.nn.Module, include_histograms: bool = True
    ) -> None:
        """Log optional weight/grad histograms (no ``param_norm`` / ``param_std`` scalars)."""
        if self.writer is None or not self.is_main or model is None or not include_histograms:
            return
        for name, param in model.named_parameters():
            clean_name = name.replace(".", "/")
            data = param.detach().float()
            self.writer.add_histogram(f"params/{clean_name}", data.cpu(), epoch)
            if param.grad is not None:
                g = param.grad.detach().float()
                self.writer.add_histogram(f"grads/{clean_name}", g.cpu(), epoch)

    def validation(self, epoch: int, metrics: dict[str, float]) -> None:
        logger.info("=== Epoch {} validation | {} ===", epoch,
                    "  ".join(f"{k.removeprefix('val/')}={v:.4f}" for k, v in metrics.items()))
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, epoch)
                short = name.removeprefix("val/")
                self.writer.add_scalar(f"eval/metric/{short}", value, epoch)

    def validation_step(self, global_step: int, epoch: int, metrics: dict[str, float]) -> None:
        """Log mid-epoch held-out validation metrics to loguru and TensorBoard at ``global_step``."""
        if not self.is_main:
            return
        summary = "  ".join(f"{k.removeprefix('val/')}={v:.4f}" for k, v in metrics.items())
        logger.info("[val step {} | epoch {}] {}", global_step, epoch, summary)
        if self.writer is not None:
            for name, value in metrics.items():
                self.writer.add_scalar(name, value, global_step)
                short = name.removeprefix("val/")
                self.writer.add_scalar(f"eval/metric/{short}", value, global_step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
