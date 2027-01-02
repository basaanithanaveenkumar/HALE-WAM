"""Standard MeanFlow, REPA, image-space, motion, and auxiliary loss runner."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from Navik_VLA.nn.models.visual_prediction.world_model_aux_loss_helper import WorldModelAuxLossHelper
from Navik_VLA.nn.models.visual_prediction.world_model_loss_context import WorldModelLossContext


class WorldModelStandardLoss:
    """Computes standard pixel/geometry or joint DINO MeanFlow loss + auxiliary terms."""

    @staticmethod
    def compute(
        predictor,
        metrics: dict[str, torch.Tensor],
        targets: torch.Tensor,
        targets_flat: torch.Tensor,
        frame_conditions: torch.Tensor,
        raw_frame_conditions: torch.Tensor,
        pred_ego_flat: torch.Tensor | None,
        context_tokens: torch.Tensor | None,
        highway_flat: torch.Tensor | None,
        x_prior: torch.Tensor | None,
        dino_targets: torch.Tensor | None,
        geometry_valid: torch.Tensor | None,
        future_ego_motion: torch.Tensor | None,
        future_all_camera_ego_motion: torch.Tensor | None,
        *,
        batch_size: int,
        frame_count: int,
        channel_count: int,
        height: int,
        width: int,
        ssim_weight: float,
        temporal_weight: float,
        step_val: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Run MeanFlow (single or joint), REPA, SNR-gated image/geom/ego/temporal losses."""
        repa_capture: dict[str, torch.Tensor] = {}
        if predictor.uses_joint_dino_flow and dino_targets is not None:
            pair_fn = predictor.pair_velocity_fn(
                frame_conditions, highway_frames=highway_flat,
                context_tokens=context_tokens, num_frames=frame_count,
            )
            flow_out = predictor.mean_flow.loss_pair(
                pair_fn, targets_flat, dino_targets, predictor.channel_weights,
                dino_weight=predictor.dino_loss_weight, x_prior=x_prior,
                prior_std=predictor.prior_std, step=step_val,
            )
            metrics["loss_dino_flow"] = flow_out["dino_mse"]
        else:
            vel_fn = predictor.velocity_fn(
                frame_conditions, highway_frames=highway_flat, context_tokens=context_tokens,
                num_frames=frame_count, repa_capture=repa_capture if dino_targets is not None else None,
            )
            flow_out = predictor.mean_flow.loss(
                vel_fn, targets_flat, predictor.channel_weights,
                x_prior=x_prior, prior_std=predictor.prior_std, step=step_val,
            )

        zero = torch.tensor(0.0, device=device)
        repa_loss = zero
        if not predictor.uses_joint_dino_flow and dino_targets is not None and "feat" in repa_capture:
            repa_feat = repa_capture["feat"].float()  # [B*F, P, D]
            if repa_feat.shape[:2] == dino_targets.shape[:2]:
                repa_loss = (1.0 - F.cosine_similarity(repa_feat, dino_targets.float(), dim=-1)).mean()
                metrics["loss_dino_flow"] = repa_loss

        predicted_velocity = flow_out["prediction"]  # [B*F, C, H, W]
        metrics["loss_rgb_flow"] = flow_out["loss"]
        metrics["loss_rgb_flow_mse"] = flow_out["mse"]
        per_ch = flow_out.get("per_channel_mse")
        metrics["loss_rgb"] = (
            per_ch[predictor.targets.slice("rgb")].mean()
            if (predictor.targets.has_rgb and per_ch is not None)
            else zero
        )
        metrics["loss_dino"] = metrics.get("loss_dino_flow", zero).detach()

        instant_mask, snr_mask, clean_snr, snr_scale = WorldModelLossContext.compute_snr_clean_estimate(
            flow_out, predicted_velocity, targets_flat
        )
        if "depth" in predictor.targets.names and bool(instant_mask.any()):
            start_all = flow_out["r"][instant_mask].view(-1, 1, 1, 1)  # [M, 1, 1, 1]
            est_inst = flow_out["z_r"][instant_mask] + (1.0 - start_all) * predicted_velocity[instant_mask]
            metrics["depth_estimate"] = est_inst[:, predictor.targets.slice("depth")]
            metrics["estimate_rows"] = instant_mask.nonzero()[:, 0]
            metrics["estimate_frames"] = frame_count

        edge_loss, ssim_loss = predictor._compute_image_space_losses(
            clean_snr, targets_flat, snr_mask, ssim_weight=ssim_weight, device=device
        )
        edge_loss, ssim_loss = edge_loss * snr_scale, ssim_loss * snr_scale
        metrics["loss_rgb_edge"] = edge_loss
        metrics["loss_rgb_ssim"] = ssim_loss
        if clean_snr is not None and predictor.targets.has_rgb:
            metrics["world_model/rgb_psnr"] = WorldModelAuxLossHelper.compute_rgb_psnr(
                predictor, clean_snr, targets_flat, snr_mask, device
            )

        motion_rgb_loss = zero
        if predictor.motion_loss is not None and predictor.targets.has_rgb and clean_snr is not None and highway_flat is not None:
            rgb_c = predictor.rgb_channels
            motion_rgb_loss = predictor.motion_loss(
                clean_snr[:, :rgb_c].float(),
                targets_flat[snr_mask][:, :rgb_c].float(),
                highway_flat[snr_mask][:, :rgb_c].float(),
            ) * snr_scale
            metrics["loss_rgb_motion"] = motion_rgb_loss

        aux_metrics, geometry_total, flow_total = predictor._compute_auxiliary_losses(
            clean_snr, targets_flat, snr_mask, geometry_valid,
            batch_size=batch_size, frame_count=frame_count, height=height, width=width, device=device,
        )
        geometry_total, flow_total = geometry_total * snr_scale, flow_total * snr_scale
        metrics.update(aux_metrics)

        ego_metrics, ego_total = predictor._compute_ego_motion_loss(
            raw_frame_conditions, pred_ego_flat, future_ego_motion,
            future_all_camera_ego_motion, batch_size, frame_count, device,
        )
        metrics.update(ego_metrics)

        temporal_loss, depth_res_loss, depth_tgm_loss = WorldModelLossContext.compute_temporal_and_residual_losses(
            predictor, metrics, flow_out, predicted_velocity, targets, targets_flat,
            geometry_valid, instant_mask, snr_mask, clean_snr, snr_scale,
            batch_size=batch_size, frame_count=frame_count, channel_count=channel_count,
            height=height, width=width, temporal_weight=temporal_weight, device=device,
        )
        predictor._fill_detached_modality_metrics(metrics, flow_out, predicted_velocity, targets_flat)
        metrics["loss_rgb_total"] = (
            flow_out["loss"] + predictor.dino_loss_weight * repa_loss + predictor.rgb_edge_loss_weight * edge_loss
            + ssim_weight * ssim_loss + motion_rgb_loss + temporal_weight * temporal_loss
            + predictor.geometry_loss_weight * geometry_total + predictor.depth_residual_loss_weight * depth_res_loss
            + predictor.depth_temporal_weight * depth_tgm_loss + predictor.optical_flow_loss_weight * flow_total
            + predictor.ego_motion_loss_weight * ego_total
        )
        metrics.update(predictor._collect_dysample_metrics())
        return metrics
