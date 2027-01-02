"""Project-page-themed per-epoch diagnostic WebP plots (loss share, horizon error, NFE sweep)."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame


class EpochDiagnosticsRenderer:
    """Renders fail-soft, RNG-isolated diagnostic WebP plots for an epoch folder."""

    @classmethod
    def render(
        cls,
        folder: Path,
        root_out: Path,
        *,
        model: torch.nn.Module | None,
        batch: dict | None,
        device: torch.device,
        epoch: int,
        prediction_horizon_seconds: float,
        amp_dtype: torch.dtype | None = None,
    ) -> list[Path]:
        """Render loss-share plot and optional world-model NFE sweep / error strips."""
        from Navik_VLA.visualization.loss_share_plot import LossSharePlot

        paths: list[Path] = []
        log_path = root_out / "train.log"
        if log_path.is_file():
            try:
                plot_path = LossSharePlot().render(folder, log_path, title=f"Epoch {epoch} Training Losses")
                if plot_path is not None and plot_path.is_file():
                    paths.append(plot_path)
            except Exception as exc:
                logger.warning("LossSharePlot failed ({})", exc)

        if model is None or batch is None or "future_frames" not in batch:
            return paths
        predictor = getattr(model, "meanflow_visual_predictor", None)
        if predictor is None or not getattr(predictor.targets, "has_rgb", True):
            return paths
        try:
            paths.extend(
                cls._render_world_model_diagnostics(
                    folder,
                    model,
                    predictor,
                    batch,
                    device=device,
                    epoch=epoch,
                    prediction_horizon_seconds=prediction_horizon_seconds,
                    amp_dtype=amp_dtype,
                )
            )
        except Exception as exc:
            logger.warning("world-model diagnostic WebP plots failed ({})", exc)
        return paths

    @staticmethod
    def _render_world_model_diagnostics(
        folder: Path,
        model: torch.nn.Module,
        predictor: torch.nn.Module,
        batch: dict,
        *,
        device: torch.device,
        epoch: int,
        prediction_horizon_seconds: float,
        amp_dtype: torch.dtype | None,
    ) -> list[Path]:
        """Run RNG-isolated, eval-mode NFE sweep and error plots using unnormalized RGB."""
        from Navik_VLA.visualization.horizon_error_plot import HorizonErrorPlot
        from Navik_VLA.visualization.nfe_sweep_plot import NfeSweepPlot
        from Navik_VLA.visualization.prediction_error_strip import PredictionErrorStrip

        cfg = getattr(model, "config", None)
        mean = torch.tensor(getattr(cfg, "img_mean", (0.485, 0.456, 0.406))).view(1, 1, 3, 1, 1)
        std = torch.tensor(getattr(cfg, "img_std", (0.229, 0.224, 0.225))).view(1, 1, 3, 1, 1)
        present_norm = last_observed_frame(batch["images"][:1], batch.get("image_mask")).to(device)
        gt_norm = batch["future_frames"][:1].detach().float().cpu()
        gt_rgb = (gt_norm * std + mean).clamp(0.0, 1.0)
        present_rgb = (present_norm.detach().float().cpu().unsqueeze(1) * std + mean).clamp(0.0, 1.0)[0, 0]
        n_frames = int(gt_rgb.size(1))
        dt_seconds = float(prediction_horizon_seconds) / max(1, n_frames)
        raw_alpha = getattr(cfg, "world_model_motion_loss_alpha", None)
        alpha = float(4.0 if raw_alpha is None else raw_alpha)
        tau = float(getattr(cfg, "world_model_motion_loss_tau", 0.15) or 0.15)
        height, width = int(gt_rgb.size(-2)), int(gt_rgb.size(-1))

        was_training = model.training
        model.eval()
        samples_nfe: dict[int, torch.Tensor] = {}
        pred_rgb, pred_depth, gt_depth, valid_mask = None, None, None, None
        fork_devices = [device] if device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=fork_devices), torch.no_grad():
                images_b = batch["images"][:1].to(device)
                input_ids_b = batch["input_ids"][:1].to(device)
                attn_mask_b = batch["attention_mask"][:1].to(device)
                states_b = batch["states"][:1].to(device)
                img_mask_b = batch["image_mask"][:1].to(device) if batch.get("image_mask") is not None else None
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, action_hiddens, visual_context_emb, world_video_query_hiddens = model(
                        images=images_b,
                        input_ids=input_ids_b,
                        attention_mask=attn_mask_b,
                        states=states_b,
                        image_mask=img_mask_b,
                    )
                for nfe in (1, 2, 4, 8):
                    torch.manual_seed(0)
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        pred_norm = predictor.predict_future_frames(
                            height,
                            width,
                            visual_context_emb,
                            num_frames=n_frames,
                            num_steps=nfe,
                            world_video_query_hiddens=world_video_query_hiddens,
                            present_frame=present_norm,
                            action_hiddens=action_hiddens,
                        )
                    rgb = (pred_norm[:1, :, :3].detach().float().cpu() * std + mean).clamp(0.0, 1.0)
                    samples_nfe[nfe] = rgb[0, 0]
                    if nfe == 8:
                        pred_rgb = rgb
                        if getattr(predictor.targets, "has_depth", False) and "future_geometry" in batch:
                            d_slice = predictor.targets.slice("depth")
                            pred_depth = pred_norm[:1, :, d_slice].detach().float().cpu()
                            gt_depth = batch["future_geometry"][:1, :n_frames, :1].detach().float().cpu()
                            if batch.get("future_valid") is not None:
                                valid_mask = batch["future_valid"][:1, :n_frames].detach().float().cpu()
        finally:
            model.train(was_training)

        written: list[Path] = []
        if pred_rgb is not None:
            written.append(
                HorizonErrorPlot().render(
                    folder, pred_rgb, gt_rgb, pred_depth=pred_depth, gt_depth=gt_depth,
                    valid_mask=valid_mask, dt_seconds=dt_seconds, title=f"Epoch {epoch} Error vs. Horizon",
                )
            )
            written.append(
                PredictionErrorStrip().render(
                    folder, present_rgb, pred_rgb, gt_rgb, alpha=alpha, tau=tau,
                    dt_seconds=dt_seconds, title=f"Epoch {epoch} Error & Motion Mask",
                )
            )
        if samples_nfe:
            written.append(NfeSweepPlot().render(folder, samples_nfe, gt_rgb[0, 0], title=f"Epoch {epoch} MeanFlow NFE Sweep"))
        return written
