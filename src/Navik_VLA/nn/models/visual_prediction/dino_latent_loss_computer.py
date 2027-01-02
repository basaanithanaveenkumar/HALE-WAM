"""DINOv2 latent flow-matching and decoded-pixel loss computations."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


class DinoLatentLossComputer:
    """Computes PCA DINO latent flow loss and DINO-latent pixel-decoder loss."""

    @staticmethod
    def resolve_targets(
        predictor,
        future_dino_targets: torch.Tensor | None,
        future_rgb: torch.Tensor,
        batch_size: int,
        frame_count: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return precomputed DINOv2 targets or encode on the fly when enabled."""
        if not predictor.targets.has_dino:
            return None
        if future_dino_targets is not None:
            dino_dim = predictor.targets.dino_dim
            sliced = future_dino_targets[:, :frame_count]  # [B, F, P, D]
            return sliced.reshape(batch_size * frame_count, -1, dino_dim).to(
                device=device, dtype=torch.float32
            )
        if predictor.dino_encoder is not None:
            flat_rgb = future_rgb[:, :frame_count].reshape(batch_size * frame_count, 3, height, width)
            rgb_pixels = predictor._to_pixels(flat_rgb)  # [B*F, 3, H, W]
            rows = height // predictor.dit_rgb.patch_size
            cols = width // predictor.dit_rgb.patch_size
            return predictor.dino_encoder(rgb_pixels, rows, cols)  # [B*F, P, D]
        return None

    @staticmethod
    def compute_flow_loss(
        predictor,
        dino_targets: torch.Tensor,
        frame_conditions: torch.Tensor,
        context_tokens: torch.Tensor | None,
        *,
        batch_size: int,
        frame_count: int,
        device: torch.device,
    ) -> dict[str, Any]:
        """Pure rectified flow-matching velocity loss in PCA-compressed DINOv2 space."""
        assert predictor.dino_pca is not None
        bf, p_count, _ = dino_targets.shape
        side = max(1, int(round(p_count**0.5)))
        pca_tokens = predictor.dino_pca(dino_targets)  # [B*F, P, pca_dim]
        pca_grid = pca_tokens.transpose(1, 2).reshape(bf, predictor.dino_pca.out_dim, side, side)
        if predictor.dino_pca.temporal_stack > 1:
            t_stack = predictor.dino_pca.temporal_stack
            seq = pca_grid.reshape(batch_size, frame_count, predictor.dino_pca.out_dim, side, side)
            stacked = predictor.dino_pca.stack_temporal(seq)  # [B, G, s*pca_dim, S, S]
            groups = stacked.shape[1]
            clean_latents = stacked.reshape(batch_size * groups, predictor.dino_pca.out_channels, side, side)
            cond_lat = frame_conditions.reshape(batch_size, groups, t_stack, -1).mean(dim=2).reshape(batch_size * groups, -1)
            ctx_lat = (
                context_tokens.reshape(batch_size, groups, t_stack, context_tokens.size(1), -1)
                .mean(dim=2)
                .reshape(batch_size * groups, context_tokens.size(1), -1)
                if context_tokens is not None
                else None
            )
            eff_frames = groups
        else:
            clean_latents, cond_lat, ctx_lat, eff_frames = pca_grid, frame_conditions, context_tokens, frame_count

        u = torch.rand(clean_latents.shape[0], device=device, dtype=torch.float32)  # [B*G]
        shift = predictor.timestep_shift
        sigma = (shift * u) / (1.0 + (shift - 1.0) * u)  # [B*G]
        sigma_4d = sigma.view(-1, 1, 1, 1)  # [B*G, 1, 1, 1]
        noise = torch.randn_like(clean_latents, dtype=torch.float32)  # [B*G, C_lat, S, S]
        noisy = (1.0 - sigma_4d) * clean_latents.float() + sigma_4d * noise
        target_velocity = noise - clean_latents.float()
        pred_velocity = predictor.dit_rgb(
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

    @staticmethod
    def compute_decoder_loss(
        predictor,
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
        """Run MeanFlow DiT in DINOv2 space and decode pixels via ``DinoLatentPixelDecoder``."""
        bf, p_count, dino_dim = dino_targets.shape
        side = max(1, int(round(p_count**0.5)))
        dino_grid = dino_targets.transpose(1, 2).reshape(bf, dino_dim, side, side)
        flow_out = predictor.mean_flow.loss(
            predictor.velocity_fn(frame_conditions, context_tokens=context_tokens, num_frames=frame_count),
            dino_grid,
        )
        est_dino = flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * flow_out["prediction"]
        assert predictor.dino_pixel_decoder is not None
        pred_pixels = predictor.dino_pixel_decoder(
            est_dino, height=height, width=width, present_frame=highway_flat
        )
        zero = torch.tensor(0.0, device=device)
        rgb_l1, edge_loss, ssim_loss, depth_loss = zero, zero, zero, zero
        if predictor.targets.has_rgb:
            rgb_pred = pred_pixels[:, : predictor.rgb_channels].float()
            rgb_tgt = targets_flat[:, : predictor.rgb_channels].float()
            if predictor.motion_loss is not None and highway_flat is not None:
                rgb_l1 = predictor.motion_loss(rgb_pred, rgb_tgt, highway_flat[:, : predictor.rgb_channels].float())
            else:
                rgb_l1 = F.l1_loss(rgb_pred, rgb_tgt)
            mask_all = torch.ones(bf, dtype=torch.bool, device=device)
            edge_loss, ssim_loss = predictor._compute_image_space_losses(
                pred_pixels, targets_flat, mask_all, ssim_weight=ssim_weight, device=device
            )
        if predictor.targets.has_depth:
            d_slice = predictor.targets.slice("depth")
            d_pred = pred_pixels[:, d_slice].float()
            d_tgt = targets_flat[:, d_slice].float()
            if geometry_valid is not None:
                v_flat = geometry_valid.reshape(bf, 1, height, width).float()
                depth_loss = ((d_pred - d_tgt).abs() * v_flat).sum() / v_flat.sum().clamp(min=1.0)
            else:
                depth_loss = F.l1_loss(d_pred, d_tgt)
        total = (
            predictor.dino_loss_weight * flow_out["loss"]
            + rgb_l1
            + predictor.rgb_edge_loss_weight * edge_loss
            + ssim_weight * ssim_loss
            + predictor.geometry_loss_weight * depth_loss
        )
        metrics: dict[str, Any] = {
            "loss_rgb": rgb_l1,
            "loss_rgb_flow": rgb_l1,
            "loss_rgb_flow_mse": flow_out["mse"],
            "loss_dino": flow_out["loss"],
            "loss_rgb_edge": edge_loss,
            "loss_rgb_ssim": ssim_loss,
            "loss_rgb_temporal": zero,
            "loss_depth": depth_loss,
            "loss_rgb_total": total,
        }
        metrics.update(predictor._collect_dysample_metrics())
        return metrics
