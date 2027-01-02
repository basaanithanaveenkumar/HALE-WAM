"""Loss computation mixin for RGBFramePredictor (MeanFlow, DINO latent, REPA, ego-motion)."""

from __future__ import annotations

from typing import Any

import torch
from Navik_VLA.nn.models.visual_prediction.dino_latent_loss_computer import DinoLatentLossComputer
from Navik_VLA.nn.models.visual_prediction.frame_target_assembler import assemble_world_targets
from Navik_VLA.nn.models.visual_prediction.world_model_aux_loss_helper import WorldModelAuxLossHelper
from Navik_VLA.nn.models.visual_prediction.world_model_loss_context import WorldModelLossContext
from Navik_VLA.nn.models.visual_prediction.world_model_standard_loss import WorldModelStandardLoss


class RGBPredictorLossMixin:
    """Training losses for RGBFramePredictor across pixel, DINO-latent, and joint-flow modes.

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _compute_dino_latent_flow_loss(
        self, dino_targets: torch.Tensor, frame_conditions: torch.Tensor,
        context_tokens: torch.Tensor | None, *, batch_size: int, frame_count: int,
        device: torch.device,
    ) -> dict[str, Any]:
        """Pure rectified flow-matching velocity loss in PCA-compressed DINOv2 latent space."""
        return DinoLatentLossComputer.compute_flow_loss(
            self, dino_targets, frame_conditions, context_tokens,
            batch_size=batch_size, frame_count=frame_count, device=device,
        )

    def _compute_dino_latent_loss(
        self, dino_targets: torch.Tensor, targets_flat: torch.Tensor,
        frame_conditions: torch.Tensor, context_tokens: torch.Tensor | None,
        highway_flat: torch.Tensor | None, geometry_valid: torch.Tensor | None,
        *, frame_count: int, height: int, width: int, ssim_weight: float, device: torch.device,
    ) -> dict[str, Any]:
        """Run MeanFlow DiT in DINOv2 latent space and decode pixels via DinoLatentPixelDecoder."""
        return DinoLatentLossComputer.compute_decoder_loss(
            self, dino_targets, targets_flat, frame_conditions, context_tokens, highway_flat,
            geometry_valid, frame_count=frame_count, height=height, width=width,
            ssim_weight=ssim_weight, device=device,
        )

    def _compute_ego_motion_loss(
        self, raw_frame_conditions: torch.Tensor, pred_ego_flat: torch.Tensor | None,
        future_ego_motion: torch.Tensor | None, future_all_camera_ego_motion: torch.Tensor | None,
        batch_size: int, frame_count: int, device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Compute primary and optional multi-camera ego-motion losses."""
        return WorldModelAuxLossHelper.compute_ego_motion_loss(
            self, raw_frame_conditions, pred_ego_flat, future_ego_motion,
            future_all_camera_ego_motion, batch_size, frame_count, device,
        )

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

        highway_flat = WorldModelLossContext.build_highway_flat(self, present_frame, batch_size, frame_count)
        per_frame_contexts = WorldModelLossContext.build_per_frame_contexts(
            self.context_window, text_emb, future_context_emb, batch_size, frame_count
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

        return WorldModelStandardLoss.compute(
            self, metrics, targets, targets_flat, frame_conditions, raw_frame_conditions,
            pred_ego_flat, context_tokens, highway_flat, x_prior, dino_targets, geometry_valid,
            future_ego_motion, future_all_camera_ego_motion,
            batch_size=batch_size, frame_count=frame_count, channel_count=channel_count,
            height=height, width=width, ssim_weight=ssim_weight, temporal_weight=temporal_weight,
            step_val=step_val, device=device,
        )

    def _resolve_dino_targets(
        self, future_dino_targets, future_rgb, batch_size: int, frame_count: int, height: int, width: int, device
    ) -> torch.Tensor | None:
        """Load precomputed DINOv2 targets or encode them on the fly when enabled."""
        return DinoLatentLossComputer.resolve_targets(
            self, future_dino_targets, future_rgb, batch_size, frame_count, height, width, device
        )

    def _fill_detached_modality_metrics(self, metrics, flow_out, predicted_velocity, targets_flat) -> None:
        """Populate detached L1 monitoring metrics for any enabled modality not yet logged."""
        WorldModelAuxLossHelper.fill_detached_modality_metrics(
            self.targets, metrics, flow_out, predicted_velocity, targets_flat
        )
