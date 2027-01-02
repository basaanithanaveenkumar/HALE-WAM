"""Context preparation and SNR/temporal/depth-residual loss helpers for RGBFramePredictor."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.nn.models.visual_prediction.frame_target_assembler import build_sliding_context_windows
from Navik_VLA.nn.models.visual_prediction.rgb_predictor_geometry_mixin import MIN_AUX_SNR_R


class WorldModelLossContext:
    """Prepares world-model conditioning tensors and post-flow auxiliary losses."""

    @staticmethod
    def build_highway_flat(
        predictor,
        present_frame: torch.Tensor | None,
        batch_size: int,
        frame_count: int,
    ) -> torch.Tensor | None:
        """Broadcast ``present_frame`` across ``frame_count`` steps when any highway/motion head is active."""
        active = (
            predictor.dit_rgb.spatial_highway_embed is not None
            or predictor.dino_pixel_decoder is not None
            or predictor.motion_loss is not None
        )
        if present_frame is None or not active:
            return None
        hw = present_frame[:, None].expand(-1, frame_count, -1, -1, -1)  # [B, F, C, H, W]
        return hw.reshape(batch_size * frame_count, hw.size(2), hw.size(3), hw.size(4))  # [B*F, C, H, W]

    @staticmethod
    def build_per_frame_contexts(
        context_window: int,
        text_emb: torch.Tensor,
        future_context_emb: torch.Tensor | None,
        batch_size: int,
        frame_count: int,
    ) -> torch.Tensor | None:
        """Assemble sliding-window per-frame conditioning contexts when history aligns."""
        if future_context_emb is None or text_emb.dim() != 3:
            return None
        tokens_per_frame = future_context_emb.size(2)
        if text_emb.size(1) < tokens_per_frame or text_emb.size(1) % tokens_per_frame != 0:
            return None
        history_tokens = text_emb.view(
            batch_size, text_emb.size(1) // tokens_per_frame, tokens_per_frame, -1
        )  # [B, H_f, P, D]
        return build_sliding_context_windows(
            history_tokens,
            future_context_emb,
            num_frames=frame_count,
            context_window=context_window,
        )

    @staticmethod
    def compute_snr_clean_estimate(
        flow_out: dict[str, torch.Tensor],
        predicted_velocity: torch.Tensor,
        targets_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute instant-time mask, SNR-gated mask, clean estimate, and SNR weight scale."""
        instant_mask = flow_out["t"] == flow_out["r"]  # [B*F]
        snr_mask = instant_mask & (flow_out["r"] >= MIN_AUX_SNR_R)  # [B*F]
        if not bool(snr_mask.any()):
            return instant_mask, snr_mask, None, targets_flat.new_zeros(())
        r_snr = flow_out["r"][snr_mask]  # [M]
        snr_scale = r_snr.float().pow(2).mean()
        clean_snr = flow_out["z_r"][snr_mask] + (1.0 - r_snr.view(-1, 1, 1, 1)) * predicted_velocity[snr_mask]
        return instant_mask, snr_mask, clean_snr, snr_scale

    @staticmethod
    def compute_temporal_and_residual_losses(
        predictor,
        metrics: dict[str, torch.Tensor],
        flow_out: dict[str, torch.Tensor],
        predicted_velocity: torch.Tensor,
        targets: torch.Tensor,
        targets_flat: torch.Tensor,
        geometry_valid: torch.Tensor | None,
        instant_mask: torch.Tensor,
        snr_mask: torch.Tensor,
        clean_snr: torch.Tensor | None,
        snr_scale: torch.Tensor,
        *,
        batch_size: int,
        frame_count: int,
        channel_count: int,
        height: int,
        width: int,
        temporal_weight: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute RGB temporal, depth-residual, and depth temporal-gradient losses."""
        instant_2d = instant_mask.view(batch_size, frame_count)  # [B, F]
        r_2d = flow_out["r"].view(batch_size, frame_count)  # [B, F]
        est_all = (
            flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * predicted_velocity
        ).view(batch_size, frame_count, channel_count, height, width)  # [B, F, C, H, W]

        zero = torch.tensor(0.0, device=device)
        temporal_loss = zero
        if temporal_weight > 0 and frame_count >= 2 and predictor.targets.has_rgb:
            temporal_loss = predictor._masked_temporal_diff_loss(
                est_all[:, :, : predictor.rgb_channels],
                targets[:, :, : predictor.rgb_channels],
                instant_2d,
                r_2d,
            )
        metrics["loss_rgb_temporal"] = temporal_loss

        depth_res_loss = zero
        if predictor.targets.has_depth_residual and clean_snr is not None:
            dr_slice = predictor.targets.slice("depth_residual")
            dr_pred = clean_snr[:, dr_slice].float()  # [M, C_dr, H, W]
            dr_tgt = targets_flat[snr_mask][:, dr_slice].float()  # [M, C_dr, H, W]
            if geometry_valid is not None:
                v_flat = geometry_valid.reshape(batch_size * frame_count, 1, height, width)[snr_mask].float()
                depth_res_loss = (((dr_pred - dr_tgt).abs() * v_flat).sum() / v_flat.sum().clamp(min=1.0)) * snr_scale
            else:
                depth_res_loss = F.l1_loss(dr_pred, dr_tgt) * snr_scale
            metrics["loss_depth_residual"] = depth_res_loss

        depth_tgm_loss = zero
        if predictor.depth_temporal_weight > 0 and frame_count >= 2 and predictor.targets.has_depth:
            d_slice = predictor.targets.slice("depth")
            depth_tgm_loss = predictor._masked_temporal_diff_loss(
                est_all[:, :, d_slice], targets[:, :, d_slice], instant_2d, r_2d, valid_seq=geometry_valid
            )
            metrics["loss_depth_temporal"] = depth_tgm_loss

        return temporal_loss, depth_res_loss, depth_tgm_loss
