"""Image-space, geometry, optical-flow, and temporal loss helpers for RGBFramePredictor."""

from __future__ import annotations

import torch

from Navik_VLA.losses.composite.visual_prediction_loss import _ssim_loss
from Navik_VLA.nn.layers.upsampling.dy_sample import DySample

MIN_AUX_SNR_R = 0.25


class RGBPredictorGeometryMixin:
    """Geometry, image-space, optical-flow, and temporal loss helpers for RGBFramePredictor.

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _to_pixels(self, frames: torch.Tensor) -> torch.Tensor:
        """Undo dataset normalisation: ``[N, 3, H, W]`` -> pixels in ``[0, 1]``."""
        mean = frames.new_tensor(self.config.img_mean).view(1, -1, 1, 1)  # [1, 3, 1, 1]
        std = frames.new_tensor(self.config.img_std).view(1, -1, 1, 1)  # [1, 3, 1, 1]
        return (frames * std + mean).clamp(0, 1)

    def _dino_latent_grid_side(self, height: int, width: int) -> tuple[int, int]:
        """Return the ``(rows, cols)`` DINOv2 latent grid shape for a pixel resolution."""
        patch = max(1, int(getattr(self.config, "dit_patch_size", 8)))
        return max(1, height // patch), max(1, width // patch)

    def _collect_dysample_metrics(self) -> dict[str, torch.Tensor]:
        """Aggregate detached scalar diagnostics across all DySample submodules."""
        norms: list[torch.Tensor] = []
        stds: list[torch.Tensor] = []
        scopes: list[torch.Tensor] = []
        for module in self.modules():
            if isinstance(module, DySample) and module.last_offset_norm is not None:
                norms.append(module.last_offset_norm)
                if module.last_offset_std is not None:
                    stds.append(module.last_offset_std)
                if module.last_scope_mean is not None:
                    scopes.append(module.last_scope_mean)
        if not norms:
            return {}
        result = {"dysample/offset_norm": torch.stack(norms).mean().detach()}
        if stds:
            result["dysample/offset_std"] = torch.stack(stds).mean().detach()
        if scopes:
            result["dysample/scope_mean"] = torch.stack(scopes).mean().detach()
        return result

    def _compute_image_space_losses(
        self,
        clean_estimate: torch.Tensor | None,
        targets_flat: torch.Tensor,
        snr_mask: torch.Tensor,
        *,
        ssim_weight: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-scale derivative edge loss and SSIM on high-SNR RGB estimates."""
        edge_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        if clean_estimate is None or not self.targets.has_rgb:
            return edge_loss, ssim_loss

        pred_pixels = self._to_pixels(clean_estimate[:, : self.rgb_channels])  # [N, 3, H, W]
        target_pixels = self._to_pixels(targets_flat[snr_mask][:, : self.rgb_channels])  # [N, 3, H, W]
        valid_mask = torch.ones_like(pred_pixels[:, :1], dtype=torch.float32)
        edge_loss = self.rgb_edge_loss(
            pred_pixels.float().clamp(0, 1), target_pixels.float().clamp(0, 1), valid_mask
        )
        if ssim_weight > 0:
            ssim_loss = _ssim_loss(pred_pixels, target_pixels)
        return edge_loss, ssim_loss

    def _compute_auxiliary_losses(
        self,
        clean_estimate: torch.Tensor | None,
        targets_flat: torch.Tensor,
        snr_mask: torch.Tensor,
        geometry_valid: torch.Tensor | None,
        *,
        batch_size: int,
        frame_count: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Compute optional surface-geometry and optical-flow losses on ``clean_estimate``."""
        metrics: dict[str, torch.Tensor] = {}
        geometry_total = torch.tensor(0.0, device=device)
        flow_total = torch.tensor(0.0, device=device)
        if clean_estimate is None or geometry_valid is None:
            return metrics, geometry_total, flow_total

        valid_flat = geometry_valid.reshape(batch_size * frame_count, 1, height, width)[snr_mask]
        if self.geometry_loss is not None:
            pred_parts, target_parts = [], []
            for modality in ("depth", "normal"):
                if getattr(self.targets, f"has_{modality}"):
                    modality_slice = self.targets.slice(modality)
                    pred_parts.append(clean_estimate[:, modality_slice])
                    target_parts.append(targets_flat[snr_mask][:, modality_slice])
            geom_metrics = self.geometry_loss(
                torch.cat(pred_parts, dim=1), torch.cat(target_parts, dim=1), valid_flat
            )
            metrics.update(geom_metrics)
            geometry_total = geom_metrics["loss_geometry"]

        if self.optical_flow_loss is not None:
            flow_slice = self.targets.slice("optical_flow")
            flow_metrics = self.optical_flow_loss(
                clean_estimate[:, flow_slice], targets_flat[snr_mask][:, flow_slice], valid_flat
            )
            metrics.update(flow_metrics)
            flow_total = flow_metrics["loss_optical_flow"]

        return metrics, geometry_total, flow_total

    def _masked_temporal_diff_loss(
        self,
        pred_seq: torch.Tensor,
        target_seq: torch.Tensor,
        instant_2d: torch.Tensor,
        r_2d: torch.Tensor,
        valid_seq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute SNR-weighted temporal difference loss strictly on instantaneous pairs (r == t)."""
        if pred_seq.size(1) < 2:
            return pred_seq.new_zeros(())
        pair_mask = (
            instant_2d[:, 1:]
            & instant_2d[:, :-1]
            & (r_2d[:, 1:] >= MIN_AUX_SNR_R)
            & (r_2d[:, :-1] >= MIN_AUX_SNR_R)
        )
        if not bool(pair_mask.any()):
            return pred_seq.new_zeros(())
        pair_snr = (r_2d[:, 1:].float() * r_2d[:, :-1].float()) * pair_mask.float()  # [B, F-1]
        dp = pred_seq.float()[:, 1:] - pred_seq.float()[:, :-1]  # [B, F-1, C, H, W]
        dt = target_seq.float()[:, 1:] - target_seq.float()[:, :-1]  # [B, F-1, C, H, W]
        err = (dp - dt).abs()  # [B, F-1, C, H, W]
        w = pair_snr[:, :, None, None, None]  # [B, F-1, 1, 1, 1]
        if valid_seq is not None:
            w = w * valid_seq[:, 1:].float() * valid_seq[:, :-1].float()
        spatial_area = float(pred_seq.size(2) * pred_seq.size(3) * pred_seq.size(4))
        denom = (w.sum() * (pred_seq.size(2) if valid_seq is not None else spatial_area)).clamp(min=1.0)
        if valid_seq is None:
            denom = (pair_snr.sum() * spatial_area).clamp(min=1.0)
        return (err * w).sum() / denom
