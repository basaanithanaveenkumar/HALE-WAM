"""Auxiliary ego-motion, PSNR, and detached modality metric helpers for RGBFramePredictor."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class WorldModelAuxLossHelper:
    """Computes ego-motion losses, RGB PSNR, and detached modality L1 monitors."""

    @staticmethod
    def compute_ego_motion_loss(
        predictor,
        raw_frame_conditions: torch.Tensor,
        pred_ego_flat: torch.Tensor | None,
        future_ego_motion: torch.Tensor | None,
        future_all_camera_ego_motion: torch.Tensor | None,
        batch_size: int,
        frame_count: int,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compute primary and optional multi-camera ego-motion smooth-L1 losses."""
        metrics: dict[str, torch.Tensor] = {}
        ego_total = torch.tensor(0.0, device=device)
        if predictor.ego_motion_head is not None:
            if pred_ego_flat is None:
                pred_ego_flat = predictor.ego_motion_head(raw_frame_conditions)
            pred_ego = pred_ego_flat.view(batch_size, frame_count, 6)  # [B, F, 6]
            metrics["ego_motion_pred"] = pred_ego
            if future_ego_motion is not None:
                tgt = future_ego_motion[:, :frame_count].float()  # [B, F, 6]
                ego_total = F.smooth_l1_loss(pred_ego, tgt, beta=0.05)
                metrics["loss_ego_motion"] = ego_total
        if predictor.all_camera_ego_motion_head is not None:
            raw_all = predictor.all_camera_ego_motion_head(raw_frame_conditions)
            pred_all_cam = raw_all.view(batch_size, frame_count, predictor.ego_motion_num_cameras, 6).permute(0, 2, 1, 3)
            metrics["all_camera_ego_motion_pred"] = pred_all_cam
            if future_all_camera_ego_motion is not None:
                tgt_all = future_all_camera_ego_motion.float()
                n_cam = min(pred_all_cam.size(1), tgt_all.size(1))
                n_fr = min(pred_all_cam.size(2), tgt_all.size(2))
                all_cam_loss = F.smooth_l1_loss(
                    pred_all_cam[:, :n_cam, :n_fr], tgt_all[:, :n_cam, :n_fr], beta=0.05
                )
                metrics["loss_all_camera_ego_motion"] = all_cam_loss
                ego_total = ego_total + all_cam_loss
        return metrics, ego_total

    @staticmethod
    def compute_rgb_psnr(
        predictor,
        clean_snr: torch.Tensor,
        targets_flat: torch.Tensor,
        snr_mask: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute detached RGB PSNR (dB) over SNR-eligible frames."""
        rgb_sl = predictor.targets.slice("rgb")
        mean_t = torch.tensor(predictor.config.img_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(predictor.config.img_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        pred_01 = (clean_snr[:, rgb_sl].float() * std_t + mean_t).clamp(0.0, 1.0)  # [N, 3, H, W]
        gt_01 = (targets_flat[snr_mask, rgb_sl].float() * std_t + mean_t).clamp(0.0, 1.0)  # [N, 3, H, W]
        rgb_mse = ((pred_01 - gt_01) ** 2).mean().clamp(min=1e-12)
        return (-10.0 * torch.log10(rgb_mse)).clamp(max=60.0).detach()

    @staticmethod
    def fill_detached_modality_metrics(
        targets,
        metrics: dict[str, torch.Tensor],
        flow_out: dict[str, torch.Tensor],
        predicted_velocity: torch.Tensor,
        targets_flat: torch.Tensor,
    ) -> None:
        """Populate detached L1 monitoring metrics for any enabled modality not yet logged."""
        t_det = flow_out["r"].detach().view(-1, 1, 1, 1)
        est_all_det = flow_out["z_r"].detach() + (1.0 - t_det) * predicted_velocity.detach()
        for name in ("depth", "depth_residual", "normal", "optical_flow"):
            key = f"loss_{name}"
            if getattr(targets, f"has_{name}") and key not in metrics:
                sl = targets.slice(name)
                metrics[key] = (est_all_det[:, sl].float() - targets_flat[:, sl].float()).abs().mean()
