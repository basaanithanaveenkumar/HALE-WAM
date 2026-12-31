"""Loss computation mixin for RGBFramePredictor (MeanFlow, DINO latent, REPA, ego-motion)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from Halo_VLA.nn.models.visual_prediction.frame_target_assembler import (
    assemble_world_targets,
    build_sliding_context_windows,
)
from Halo_VLA.nn.models.visual_prediction.rgb_predictor_geometry_mixin import MIN_AUX_SNR_R


class RGBPredictorLossMixin:
    """Training losses for RGBFramePredictor across pixel, DINO-latent, and joint-flow modes.

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _compute_dino_latent_flow_loss(
        self,
        dino_targets: torch.Tensor,
        frame_conditions: torch.Tensor,
        context_tokens: torch.Tensor | None,
        *,
        batch_size: int,
        frame_count: int,
        device: torch.device,
    ) -> dict[str, Any]:
        """Pure rectified flow-matching velocity loss in PCA-compressed DINOv2 latent space."""
        assert self.dino_pca is not None
        bf, p_count, _ = dino_targets.shape
        side = max(1, int(round(p_count**0.5)))
        pca_tokens = self.dino_pca(dino_targets)  # [B*F, P, pca_dim]
        pca_grid = pca_tokens.transpose(1, 2).reshape(bf, self.dino_pca.out_dim, side, side)  # [B*F, D, S, S]
        if self.dino_pca.temporal_stack > 1:
            seq = pca_grid.reshape(batch_size, frame_count, self.dino_pca.out_dim, side, side)
            stacked = self.dino_pca.stack_temporal(seq)  # [B, G, s*pca_dim, S, S]
            groups = stacked.shape[1]
            clean_latents = stacked.reshape(batch_size * groups, self.dino_pca.out_channels, side, side)
            cond_lat = (
                frame_conditions.reshape(batch_size, frame_count, -1)
                .reshape(batch_size, groups, self.dino_pca.temporal_stack, -1)
                .mean(dim=2)
                .reshape(batch_size * groups, -1)
            )
            ctx_lat = (
                context_tokens.reshape(batch_size, frame_count, context_tokens.size(1), -1)
                .reshape(batch_size, groups, self.dino_pca.temporal_stack, context_tokens.size(1), -1)
                .mean(dim=2)
                .reshape(batch_size * groups, context_tokens.size(1), -1)
                if context_tokens is not None
                else None
            )
            eff_frames = groups
        else:
            clean_latents, cond_lat, ctx_lat, eff_frames = pca_grid, frame_conditions, context_tokens, frame_count

        u = torch.rand(clean_latents.shape[0], device=device, dtype=torch.float32)  # [B*G]
        shift = self.timestep_shift
        sigma = (shift * u) / (1.0 + (shift - 1.0) * u)  # [B*G]
        sigma_4d = sigma.view(-1, 1, 1, 1)  # [B*G, 1, 1, 1]
        noise = torch.randn_like(clean_latents, dtype=torch.float32)  # [B*G, C_lat, S, S]
        noisy = (1.0 - sigma_4d) * clean_latents.float() + sigma_4d * noise
        target_velocity = noise - clean_latents.float()

        pred_velocity = self.dit_rgb(
            noisy.to(dtype=cond_lat.dtype),
            sigma.to(dtype=cond_lat.dtype),
            cond_lat,
            interval=torch.zeros_like(sigma, dtype=cond_lat.dtype),
            context_tokens=ctx_lat,
            num_frames=eff_frames,
        )
        loss_dino = F.mse_loss(pred_velocity.float(), target_velocity)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return {
            "loss_dino": loss_dino,
            "loss_rgb_flow": loss_dino,
            "loss_rgb_flow_mse": loss_dino.detach(),
            "loss_rgb": zero,
            "loss_rgb_edge": zero,
            "loss_rgb_ssim": zero,
            "loss_rgb_temporal": zero,
            "loss_rgb_total": loss_dino,
            "dit_intermediate_features": pred_velocity.detach(),
        }

    def _compute_dino_latent_loss(
        self,
        dino_targets: torch.Tensor,
        targets_flat: torch.Tensor,
        frame_conditions: torch.Tensor,
        context_tokens: torch.Tensor | None,
        highway_flat: torch.Tensor | None,
        geometry_valid: torch.Tensor | None,
        *,
        frame_count: int,
        height: int,
        width: int,
        ssim_weight: float,
        device: torch.device,
    ) -> dict[str, Any]:
        """Run MeanFlow DiT in DINOv2 latent space and decode pixels via DinoLatentPixelDecoder."""
        bf, p_count, dino_dim = dino_targets.shape
        side = max(1, int(round(p_count**0.5)))
        dino_grid = dino_targets.transpose(1, 2).reshape(bf, dino_dim, side, side)
        flow_out = self.mean_flow.loss(
            self.velocity_fn(frame_conditions, context_tokens=context_tokens, num_frames=frame_count),
            dino_grid,
        )
        est_dino = flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * flow_out["prediction"]
        assert self.dino_pixel_decoder is not None
        pred_pixels = self.dino_pixel_decoder(
            est_dino, height=height, width=width, present_frame=highway_flat
        )

        rgb_l1 = torch.tensor(0.0, device=device)
        edge_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        if self.targets.has_rgb:
            rgb_pred = pred_pixels[:, : self.rgb_channels].float()
            rgb_tgt = targets_flat[:, : self.rgb_channels].float()
            if self.motion_loss is not None and highway_flat is not None:
                rgb_l1 = self.motion_loss(rgb_pred, rgb_tgt, highway_flat[:, : self.rgb_channels].float())
            else:
                rgb_l1 = F.l1_loss(rgb_pred, rgb_tgt)
            mask_all = torch.ones(bf, dtype=torch.bool, device=device)
            edge_loss, ssim_loss = self._compute_image_space_losses(
                pred_pixels, targets_flat, mask_all, ssim_weight=ssim_weight, device=device
            )

        depth_loss = torch.tensor(0.0, device=device)
        if self.targets.has_depth:
            d_slice = self.targets.slice("depth")
            d_pred = pred_pixels[:, d_slice].float()
            d_tgt = targets_flat[:, d_slice].float()
            if geometry_valid is not None:
                v_flat = geometry_valid.reshape(bf, 1, height, width).float()
                depth_loss = ((d_pred - d_tgt).abs() * v_flat).sum() / v_flat.sum().clamp(min=1.0)
            else:
                depth_loss = F.l1_loss(d_pred, d_tgt)

        total = (
            self.dino_loss_weight * flow_out["loss"]
            + rgb_l1
            + self.rgb_edge_loss_weight * edge_loss
            + ssim_weight * ssim_loss
            + self.geometry_loss_weight * depth_loss
        )
        metrics: dict[str, Any] = {
            "loss_rgb": rgb_l1,
            "loss_rgb_flow": rgb_l1,
            "loss_rgb_flow_mse": flow_out["mse"],
            "loss_dino": flow_out["loss"],
            "loss_rgb_edge": edge_loss,
            "loss_rgb_ssim": ssim_loss,
            "loss_rgb_temporal": torch.tensor(0.0, device=device),
            "loss_depth": depth_loss,
            "loss_rgb_total": total,
        }
        metrics.update(self._collect_dysample_metrics())
        return metrics

    def _compute_ego_motion_loss(
        self,
        raw_frame_conditions: torch.Tensor,
        pred_ego_flat: torch.Tensor | None,
        future_ego_motion: torch.Tensor | None,
        future_all_camera_ego_motion: torch.Tensor | None,
        batch_size: int,
        frame_count: int,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compute primary and optional multi-camera ego-motion losses."""
        metrics: dict[str, torch.Tensor] = {}
        ego_total = torch.tensor(0.0, device=device)
        if self.ego_motion_head is not None:
            if pred_ego_flat is None:
                pred_ego_flat = self.ego_motion_head(raw_frame_conditions)
            pred_ego = pred_ego_flat.view(batch_size, frame_count, 6)
            metrics["ego_motion_pred"] = pred_ego
            if future_ego_motion is not None:
                ego_total = F.smooth_l1_loss(pred_ego, future_ego_motion[:, :frame_count].float(), beta=0.05)
                metrics["loss_ego_motion"] = ego_total
        if self.all_camera_ego_motion_head is not None:
            pred_all_cam = (
                self.all_camera_ego_motion_head(raw_frame_conditions)
                .view(batch_size, frame_count, self.ego_motion_num_cameras, 6)
                .permute(0, 2, 1, 3)
            )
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

    def compute_loss(
        self,
        future_rgb: torch.Tensor,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        world_video_query_hiddens: torch.Tensor | None = None,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        future_context_emb: torch.Tensor | None = None,
        cfg_dropout_prob: float | None = None,
        future_geometry: torch.Tensor | None = None,
        geometry_valid: torch.Tensor | None = None,
        future_optical_flow: torch.Tensor | None = None,
        future_ego_motion: torch.Tensor | None = None,
        future_all_camera_ego_motion: torch.Tensor | None = None,
        future_dino_targets: torch.Tensor | None = None,
        future_depth_residual: torch.Tensor | None = None,
        present_frame: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute MeanFlow, REPA, SNR-weighted image/geometry, temporal, and ego-motion losses."""
        metrics: dict[str, torch.Tensor] = {}
        if future_rgb.dim() == 4:
            future_rgb = future_rgb.unsqueeze(1)
        if self.training:
            self._train_steps.add_(1)
            self._step_counter += 1
        step_val = self._step_counter

        frame_count = min(num_frames, future_rgb.size(1), self.num_predict_frames)
        if self.uses_dino_latent_flow:
            batch_size, _, _, height, width = future_rgb.shape
            targets = future_rgb[:, :frame_count]
            channel_count = targets.size(2)
        else:
            targets, geometry_valid = assemble_world_targets(
                self.targets,
                future_rgb=future_rgb,
                num_frames=frame_count,
                future_geometry=future_geometry,
                geometry_valid=geometry_valid,
                future_optical_flow=future_optical_flow,
                future_depth_residual=future_depth_residual,
            )
            batch_size, frame_count, channel_count, height, width = targets.shape
        device = targets.device

        highway_flat = None
        if present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None
            or self.dino_pixel_decoder is not None
            or self.motion_loss is not None
        ):
            hw = present_frame[:, None].expand(-1, frame_count, -1, -1, -1)
            highway_flat = hw.reshape(batch_size * frame_count, hw.size(2), hw.size(3), hw.size(4))

        per_frame_contexts = None
        if future_context_emb is not None and text_emb.dim() == 3:
            tokens_per_frame = future_context_emb.size(2)
            if text_emb.size(1) >= tokens_per_frame and text_emb.size(1) % tokens_per_frame == 0:
                history_tokens = text_emb.view(
                    batch_size, text_emb.size(1) // tokens_per_frame, tokens_per_frame, -1
                )
                per_frame_contexts = build_sliding_context_windows(
                    history_tokens,
                    future_context_emb,
                    num_frames=frame_count,
                    context_window=self.context_window,
                )

        drop_p = self.cfg_dropout_prob if cfg_dropout_prob is None else float(cfg_dropout_prob)
        cfg_drop_mask = (
            torch.rand(batch_size, device=device) < drop_p if self.training and drop_p > 0.0 else None
        )
        frame_conditions = self._create_all_frame_contexts(
            text_emb,
            frame_count,
            world_video_query_hiddens,
            per_frame_contexts=per_frame_contexts,
            cfg_drop_mask=cfg_drop_mask,
        )
        raw_frame_conditions = frame_conditions
        pred_ego_flat: torch.Tensor | None = None
        if self.ego_motion_head is not None and self.ego_motion_embedder is not None:
            pred_ego_flat = self.ego_motion_head(raw_frame_conditions)
            frame_conditions = frame_conditions + self.ego_motion_embedder(pred_ego_flat).to(
                dtype=frame_conditions.dtype
            )
        context_tokens = self._build_spatial_action_tokens(
            text_emb, frame_count, per_frame_contexts=per_frame_contexts, action_hiddens=action_hiddens
        )
        x_prior = self.build_spatial_prior(
            text_emb, frame_count, height, width, per_frame_contexts=per_frame_contexts
        )
        targets_flat = targets.reshape(batch_size * frame_count, channel_count, height, width)

        dino_targets = self._resolve_dino_targets(
            future_dino_targets, future_rgb, batch_size, frame_count, height, width, device
        )
        if self.uses_dino_latent_flow and dino_targets is not None:
            return self._compute_dino_latent_flow_loss(
                dino_targets, frame_conditions, context_tokens,
                batch_size=batch_size, frame_count=frame_count, device=device,
            )
        if self.uses_dino_latent_dit and dino_targets is not None:
            return self._compute_dino_latent_loss(
                dino_targets, targets_flat, frame_conditions, context_tokens, highway_flat, geometry_valid,
                frame_count=frame_count, height=height, width=width, ssim_weight=ssim_weight, device=device,
            )

        repa_capture: dict[str, torch.Tensor] = {}
        if self.uses_joint_dino_flow and dino_targets is not None:
            flow_out = self.mean_flow.loss_pair(
                self.pair_velocity_fn(
                    frame_conditions, highway_frames=highway_flat,
                    context_tokens=context_tokens, num_frames=frame_count,
                ),
                targets_flat, dino_targets, self.channel_weights,
                dino_weight=self.dino_loss_weight, x_prior=x_prior, prior_std=self.prior_std, step=step_val,
            )
            metrics["loss_dino_flow"] = flow_out["dino_mse"]
        else:
            flow_out = self.mean_flow.loss(
                self.velocity_fn(
                    frame_conditions, highway_frames=highway_flat, context_tokens=context_tokens,
                    num_frames=frame_count, repa_capture=repa_capture if dino_targets is not None else None,
                ),
                targets_flat, self.channel_weights, x_prior=x_prior, prior_std=self.prior_std, step=step_val,
            )

        repa_loss = torch.tensor(0.0, device=device)
        if not self.uses_joint_dino_flow and dino_targets is not None and "feat" in repa_capture:
            repa_feat = repa_capture["feat"].float()
            if repa_feat.shape[:2] == dino_targets.shape[:2]:
                repa_loss = (1.0 - F.cosine_similarity(repa_feat, dino_targets.float(), dim=-1)).mean()
                metrics["loss_dino_flow"] = repa_loss

        predicted_velocity = flow_out["prediction"]
        metrics["loss_rgb_flow"] = flow_out["loss"]
        metrics["loss_rgb_flow_mse"] = flow_out["mse"]
        per_ch = flow_out.get("per_channel_mse")
        metrics["loss_rgb"] = (
            per_ch[self.targets.slice("rgb")].mean()
            if (self.targets.has_rgb and per_ch is not None)
            else torch.tensor(0.0, device=device)
        )
        metrics["loss_dino"] = metrics.get("loss_dino_flow", torch.tensor(0.0, device=device)).detach()

        instant_mask = flow_out["t"] == flow_out["r"]
        if "depth" in self.targets.names and bool(instant_mask.any()):
            start_all = flow_out["r"][instant_mask].view(-1, 1, 1, 1)
            est_inst_all = flow_out["z_r"][instant_mask] + (1.0 - start_all) * predicted_velocity[instant_mask]
            metrics["depth_estimate"] = est_inst_all[:, self.targets.slice("depth")]
            metrics["estimate_rows"] = instant_mask.nonzero()[:, 0]
            metrics["estimate_frames"] = frame_count

        snr_mask = instant_mask & (flow_out["r"] >= MIN_AUX_SNR_R)
        clean_snr = None
        snr_scale = targets_flat.new_zeros(())
        if bool(snr_mask.any()):
            r_snr = flow_out["r"][snr_mask]
            snr_scale = r_snr.float().pow(2).mean()
            clean_snr = flow_out["z_r"][snr_mask] + (1.0 - r_snr.view(-1, 1, 1, 1)) * predicted_velocity[snr_mask]

        edge_loss, ssim_loss = self._compute_image_space_losses(
            clean_snr, targets_flat, snr_mask, ssim_weight=ssim_weight, device=device
        )
        edge_loss, ssim_loss = edge_loss * snr_scale, ssim_loss * snr_scale
        metrics["loss_rgb_edge"] = edge_loss
        metrics["loss_rgb_ssim"] = ssim_loss
        if clean_snr is not None and self.targets.has_rgb:
            rgb_sl = self.targets.slice("rgb")
            mean_t = torch.tensor(self.config.img_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(self.config.img_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            pred_01 = (clean_snr[:, rgb_sl].float() * std_t + mean_t).clamp(0.0, 1.0)
            gt_01 = (targets_flat[snr_mask, rgb_sl].float() * std_t + mean_t).clamp(0.0, 1.0)
            rgb_mse = ((pred_01 - gt_01) ** 2).mean().clamp(min=1e-12)
            metrics["world_model/rgb_psnr"] = (-10.0 * torch.log10(rgb_mse)).clamp(max=60.0).detach()

        motion_rgb_loss = torch.tensor(0.0, device=device)
        if self.motion_loss is not None and self.targets.has_rgb and clean_snr is not None and highway_flat is not None:
            motion_rgb_loss = self.motion_loss(
                clean_snr[:, : self.rgb_channels].float(),
                targets_flat[snr_mask][:, : self.rgb_channels].float(),
                highway_flat[snr_mask][:, : self.rgb_channels].float(),
            ) * snr_scale
            metrics["loss_rgb_motion"] = motion_rgb_loss

        aux_metrics, geometry_total, flow_total = self._compute_auxiliary_losses(
            clean_snr, targets_flat, snr_mask, geometry_valid,
            batch_size=batch_size, frame_count=frame_count, height=height, width=width, device=device,
        )
        geometry_total, flow_total = geometry_total * snr_scale, flow_total * snr_scale
        metrics.update(aux_metrics)

        ego_metrics, ego_total = self._compute_ego_motion_loss(
            raw_frame_conditions, pred_ego_flat, future_ego_motion,
            future_all_camera_ego_motion, batch_size, frame_count, device,
        )
        metrics.update(ego_metrics)

        instant_2d = instant_mask.view(batch_size, frame_count)
        r_2d = flow_out["r"].view(batch_size, frame_count)
        est_all = (
            flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * predicted_velocity
        ).view(batch_size, frame_count, channel_count, height, width)

        temporal_loss = torch.tensor(0.0, device=device)
        if temporal_weight > 0 and frame_count >= 2 and self.targets.has_rgb:
            temporal_loss = self._masked_temporal_diff_loss(
                est_all[:, :, : self.rgb_channels], targets[:, :, : self.rgb_channels], instant_2d, r_2d
            )
        metrics["loss_rgb_temporal"] = temporal_loss

        depth_res_loss = torch.tensor(0.0, device=device)
        if self.targets.has_depth_residual and clean_snr is not None:
            dr_slice = self.targets.slice("depth_residual")
            dr_pred, dr_tgt = clean_snr[:, dr_slice].float(), targets_flat[snr_mask][:, dr_slice].float()
            if geometry_valid is not None:
                v_flat = geometry_valid.reshape(batch_size * frame_count, 1, height, width)[snr_mask].float()
                depth_res_loss = (((dr_pred - dr_tgt).abs() * v_flat).sum() / v_flat.sum().clamp(min=1.0)) * snr_scale
            else:
                depth_res_loss = F.l1_loss(dr_pred, dr_tgt) * snr_scale
            metrics["loss_depth_residual"] = depth_res_loss

        depth_tgm_loss = torch.tensor(0.0, device=device)
        if self.depth_temporal_weight > 0 and frame_count >= 2 and self.targets.has_depth:
            d_slice = self.targets.slice("depth")
            depth_tgm_loss = self._masked_temporal_diff_loss(
                est_all[:, :, d_slice], targets[:, :, d_slice], instant_2d, r_2d, valid_seq=geometry_valid
            )
            metrics["loss_depth_temporal"] = depth_tgm_loss

        self._fill_detached_modality_metrics(metrics, flow_out, predicted_velocity, targets_flat)
        metrics["loss_rgb_total"] = (
            flow_out["loss"] + self.dino_loss_weight * repa_loss + self.rgb_edge_loss_weight * edge_loss
            + ssim_weight * ssim_loss + motion_rgb_loss + temporal_weight * temporal_loss
            + self.geometry_loss_weight * geometry_total + self.depth_residual_loss_weight * depth_res_loss
            + self.depth_temporal_weight * depth_tgm_loss + self.optical_flow_loss_weight * flow_total
            + self.ego_motion_loss_weight * ego_total
        )
        metrics.update(self._collect_dysample_metrics())
        return metrics

    def _resolve_dino_targets(
        self, future_dino_targets, future_rgb, batch_size: int, frame_count: int, height: int, width: int, device
    ) -> torch.Tensor | None:
        """Load precomputed DINOv2 targets or encode them on the fly when enabled."""
        if not self.targets.has_dino:
            return None
        if future_dino_targets is not None:
            dino_dim = self.targets.dino_dim
            return future_dino_targets[:, :frame_count].reshape(batch_size * frame_count, -1, dino_dim).to(
                device=device, dtype=torch.float32
            )
        if self.dino_encoder is not None:
            rgb_pixels = self._to_pixels(
                future_rgb[:, :frame_count].reshape(batch_size * frame_count, 3, height, width)
            )
            rows = height // self.dit_rgb.patch_size
            cols = width // self.dit_rgb.patch_size
            return self.dino_encoder(rgb_pixels, rows, cols)
        return None

    def _fill_detached_modality_metrics(self, metrics, flow_out, predicted_velocity, targets_flat) -> None:
        """Populate detached L1 monitoring metrics for any enabled modality not yet logged."""
        t_det = flow_out["r"].detach().view(-1, 1, 1, 1)
        est_all_det = flow_out["z_r"].detach() + (1.0 - t_det) * predicted_velocity.detach()
        for name in ("depth", "depth_residual", "normal", "optical_flow"):
            key = f"loss_{name}"
            if getattr(self.targets, f"has_{name}") and key not in metrics:
                s = self.targets.slice(name)
                metrics[key] = (est_all_det[:, s].float() - targets_flat[:, s].float()).abs().mean()
