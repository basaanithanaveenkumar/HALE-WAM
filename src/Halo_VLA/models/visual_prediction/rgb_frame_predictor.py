"""Future-frame prediction with a Diffusion Transformer trained with MeanFlow.

Each predicted frame gets its own conditioning vector: a query (the decoder's hidden state at
``<halo_world_video>``, or a learned per-frame token) cross-attends to the context embedding, then
a frame-index embedding and an encoding of the previous frame are added. The DiT learns the
average velocity ``u(z_r, r, t)`` from noise to the target frame (see
:mod:`~Halo_VLA.models.visual_prediction.mean_flow`), so a frame is sampled in a few steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Halo_VLA.models.visual_prediction.dino_target_encoder import DinoTargetEncoder
from Halo_VLA.models.visual_prediction.frame_target_assembler import (
    assemble_world_targets,
    build_sliding_context_windows,
)
from Halo_VLA.models.visual_prediction.geometry_loss import GeometryLoss
from Halo_VLA.models.visual_prediction.losses import (
    F_func_temporal,
    _ssim_loss,
    make_dit_config,
)
from Halo_VLA.models.visual_prediction.mean_flow import MeanFlow, PairVelocityFn, VelocityFn
from Halo_VLA.models.visual_prediction.multi_scale_derivative_loss import MultiScaleDerivativeLoss
from Halo_VLA.models.visual_prediction.optical_flow_loss import OpticalFlowLoss
from Halo_VLA.models.visual_prediction.world_model_targets import WorldModelTargets
from Halo_VLA.nn.backbones import DiT
from Halo_VLA.nn.heads import EgoMotionHead

RGB_EDGE_LOSS_WEIGHT = 0.1


def _frame_pos_embedding(frame_indices: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for integer frame indices ``[N]`` -> ``[N, dim]``."""
    half = dim // 2
    freqs = torch.exp(
        -torch.arange(half, dtype=torch.float32, device=frame_indices.device)
        * (math.log(10000.0) / max(half - 1, 1))
    )
    angles = frame_indices.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class RGBFramePredictor(nn.Module):
    """DiT that predicts up to ``num_predict_frames`` future RGB/geometry/flow frames.

    Call :meth:`compute_loss` in training and :meth:`predict_future_frames` at inference.
    """

    def __init__(self, config: Any, num_predict_frames: int = 4) -> None:
        """Initialize the DiT predictor, conditioning cross-attention, and loss heads.

        Args:
            config: ``HaloVLMConfig`` (its ``dit_*`` fields and ``emb_dim``).
            num_predict_frames: maximum frames predicted per rollout; one learned token each.
        """
        super().__init__()
        self.config = config
        self.num_predict_frames = num_predict_frames
        self.context_window = max(1, int(getattr(config, "world_model_context_window", 2)))
        self.mean_flow = MeanFlow.from_config(config)

        context_dim = config.emb_dim

        self.targets = WorldModelTargets(getattr(config, "world_model_targets", ("rgb",)))
        self.rgb_channels = self.targets.rgb_channels
        self.geometry_channels = self.targets.channels - self.rgb_channels
        self.dit_rgb = DiT(
            make_dit_config(
                config,
                self.targets.channels,
                self.targets.channels,
                dino_dim=self.targets.dino_dim,
            )
        )
        self.dino_loss_weight = float(getattr(config, "dino_loss_weight", 1.0))
        self.dino_encoder: DinoTargetEncoder | None = (
            DinoTargetEncoder(
                model_name=getattr(config, "dino_model_name", "vit_small_patch14_dinov2"),
                pretrained=bool(getattr(config, "dino_pretrained", True)),
                img_size=int(getattr(config, "img_size", 224)),
            )
            if self.targets.has_dino
            else None
        )

        self.geometry_loss: GeometryLoss | None = self._build_geometry_loss(config)
        self.geometry_loss_weight = getattr(config, "geometry_loss_weight", 1.0)
        self.rgb_edge_loss = MultiScaleDerivativeLoss(levels=4, laplacian=True)
        self.optical_flow_loss: OpticalFlowLoss | None = self._build_optical_flow_loss(config)
        self.optical_flow_loss_weight = getattr(config, "optical_flow_loss_weight", 1.0)

        self.ego_motion_enabled = bool(getattr(config, "ego_motion_enabled", False))
        self.ego_motion_loss_weight = getattr(config, "ego_motion_loss_weight", 0.5)
        self.ego_motion_head: EgoMotionHead | None = (
            EgoMotionHead(context_dim, hidden_dim=max(128, context_dim // 2))
            if self.ego_motion_enabled
            else None
        )

        weights = self.targets.flow_weights(getattr(config, "rgb_flow_weight", 0.25))
        if weights is not None:
            self.register_buffer("channel_weights", weights, persistent=False)
        else:
            self.channel_weights = None

        self.world_action_tokens = nn.Parameter(torch.empty(num_predict_frames, context_dim))
        # Larger std keeps per-frame tokens distinct at init for per-frame diversity.
        nn.init.normal_(self.world_action_tokens, std=0.02 * (num_predict_frames ** 0.5))

        num_heads = getattr(config, "dit_num_heads", 12)
        attn_drop = getattr(config, "dit_attn_drop", 0.0)
        self.text_action_cross_attn = nn.MultiheadAttention(
            embed_dim=context_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=attn_drop,
        )
        self.cross_attn_norm = nn.LayerNorm(context_dim)
        self.cross_attn_proj = nn.Sequential(
            nn.Linear(context_dim, context_dim * 2),
            nn.GELU(),
            nn.Linear(context_dim * 2, context_dim),
        )
        self.proj_norm = nn.LayerNorm(context_dim)

        query_input_dim = getattr(config, "emb_dim", context_dim)
        self.wv_query_proj = (
            nn.Linear(query_input_dim, context_dim)
            if query_input_dim != context_dim
            else nn.Identity()
        )
        self.frame_pos_proj = nn.Linear(context_dim, context_dim)
        self.cfg_null_context = nn.Parameter(torch.zeros(context_dim))

    def _build_geometry_loss(self, config: Any) -> GeometryLoss | None:
        if not self.targets.surface_geometry_channels:
            return None
        return GeometryLoss(
            depth_weight=getattr(config, "depth_loss_weight", 1.0),
            normal_weight=getattr(config, "normal_loss_weight", 1.0),
            consistency_weight=getattr(config, "consistency_loss_weight", 0.1),
            depth_multiscale_weight=getattr(config, "depth_multiscale_weight", 0.5),
            normal_multiscale_weight=getattr(config, "normal_multiscale_weight", 0.5),
            multiscale_levels=getattr(config, "multiscale_levels", 4),
            has_depth=self.targets.has_depth,
            has_normal=self.targets.has_normal,
        )

    def _build_optical_flow_loss(self, config: Any) -> OpticalFlowLoss | None:
        if not self.targets.has_optical_flow:
            return None
        return OpticalFlowLoss(
            flow_weight=1.0,
            smoothness_weight=getattr(config, "optical_flow_smoothness_weight", 0.1),
        )

    def _build_frame_queries(
        self,
        batch_size: int,
        num_frames: int,
        frame_offset: int,
        world_video_query_hiddens: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Select per-frame conditioning queries ``[B, num_frames, D]``."""
        if world_video_query_hiddens is None:
            token_end = min(frame_offset + num_frames, self.num_predict_frames)
            return (
                self.world_action_tokens[frame_offset:token_end]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

        query_count = min(num_frames, world_video_query_hiddens.size(1))
        hiddens = world_video_query_hiddens[:, :query_count]
        has_token = (hiddens != 0).any(dim=-1, keepdim=True)
        learned = self.world_action_tokens[frame_offset : frame_offset + query_count].unsqueeze(0)
        queries = torch.where(has_token, self.wv_query_proj(hiddens), learned.to(hiddens.dtype))
        if query_count < num_frames:
            pad_start = frame_offset + query_count
            pad_end = min(frame_offset + num_frames, self.num_predict_frames)
            pad_tokens = (
                self.world_action_tokens[pad_start:pad_end]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )
            queries = torch.cat([queries, pad_tokens], dim=1)
        return queries

    def _create_all_frame_contexts(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        per_frame_contexts: Optional[torch.Tensor] = None,
        cfg_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build conditioning vectors ``[B * num_frames, emb_dim]`` in one batched call."""
        batch_size = text_emb.size(0)
        queries = self._build_frame_queries(
            batch_size, num_frames, frame_offset, world_video_query_hiddens
        )
        flattened_batch = batch_size * num_frames
        queries_flat = queries.reshape(flattened_batch, 1, -1)

        if per_frame_contexts is not None:
            # per_frame_contexts: [B, num_frames, W*P, D] -> [B*F, W*P, D]
            seq_len = per_frame_contexts.size(2)
            text_flat = per_frame_contexts[:, :num_frames].reshape(flattened_batch, seq_len, -1)
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            seq_len = text_seq.size(1)
            text_flat = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, seq_len, -1)
            )

        attn_out, _ = self.text_action_cross_attn(
            queries_flat, text_flat, text_flat, need_weights=False
        )
        refined = self.cross_attn_norm(attn_out.squeeze(1) + queries_flat.squeeze(1))
        condition = self.proj_norm(refined + self.cross_attn_proj(refined))

        frame_ids = torch.arange(num_frames, device=condition.device) + frame_offset
        pos_emb = _frame_pos_embedding(frame_ids, condition.size(-1))
        pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1).reshape(flattened_batch, -1)
        condition = condition + self.frame_pos_proj(pos_emb)

        if cfg_drop_mask is not None:
            drop_flat = cfg_drop_mask.unsqueeze(1).expand(-1, num_frames).reshape(flattened_batch)
            null_vec = self.cfg_null_context.to(condition.dtype).unsqueeze(0).expand(
                flattened_batch, -1
            )
            condition = torch.where(drop_flat.unsqueeze(1), null_vec, condition)

        return condition

    def velocity_fn(
        self, cond: torch.Tensor, cond_null: torch.Tensor | None = None, guidance_scale: float = 1.0
    ) -> VelocityFn:
        """Return ``u(z, r, t)`` for fixed conditioning ``cond [N, emb_dim]``."""

        def velocity(z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            conditional = self.dit_rgb(z, r, cond.to(z.dtype), interval=t - r)
            if cond_null is None or guidance_scale <= 1.0:
                return conditional
            unconditional = self.dit_rgb(z, r, cond_null.to(z.dtype), interval=t - r)
            return unconditional + guidance_scale * (conditional - unconditional)

        return velocity

    def pair_velocity_fn(
        self, cond: torch.Tensor, cond_null: torch.Tensor | None = None, guidance_scale: float = 1.0
    ) -> PairVelocityFn:
        """Return joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``."""

        def velocity(
            z_s: torch.Tensor, z_d: torch.Tensor, r: torch.Tensor, t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cond_s, cond_d = self.dit_rgb(z_s, r, cond.to(z_s.dtype), interval=t - r, x_dino=z_d)
            if cond_null is None or guidance_scale <= 1.0:
                return cond_s, cond_d
            unc_s, unc_d = self.dit_rgb(z_s, r, cond_null.to(z_s.dtype), interval=t - r, x_dino=z_d)
            return (
                unc_s + guidance_scale * (cond_s - unc_s),
                unc_d + guidance_scale * (cond_d - unc_d),
            )

        return velocity

    def _to_pixels(self, frames: torch.Tensor) -> torch.Tensor:
        """Undo dataset normalisation: ``[N, 3, H, W]`` -> pixels in ``[0, 1]``."""
        mean = frames.new_tensor(self.config.img_mean).view(1, -1, 1, 1)
        std = frames.new_tensor(self.config.img_std).view(1, -1, 1, 1)
        return (frames * std + mean).clamp(0, 1)

    def _compute_image_space_losses(
        self,
        clean_estimate: torch.Tensor | None,
        targets_flat: torch.Tensor,
        instant_mask: torch.Tensor,
        *,
        ssim_weight: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-scale derivative edge loss and SSIM on instantaneous RGB estimates."""
        edge_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        if clean_estimate is None or not self.targets.has_rgb:
            return edge_loss, ssim_loss

        pred_pixels = self._to_pixels(clean_estimate[:, : self.rgb_channels])
        target_pixels = self._to_pixels(targets_flat[instant_mask][:, : self.rgb_channels])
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
        instant_mask: torch.Tensor,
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

        valid_flat = geometry_valid.reshape(batch_size * frame_count, 1, height, width)[instant_mask]
        if self.geometry_loss is not None:
            pred_parts, target_parts = [], []
            for modality in ("depth", "normal"):
                if getattr(self.targets, f"has_{modality}"):
                    modality_slice = self.targets.slice(modality)
                    pred_parts.append(clean_estimate[:, modality_slice])
                    target_parts.append(targets_flat[instant_mask][:, modality_slice])
            geom_metrics = self.geometry_loss(
                torch.cat(pred_parts, dim=1), torch.cat(target_parts, dim=1), valid_flat
            )
            metrics.update(geom_metrics)
            geometry_total = geom_metrics["loss_geometry"]

        if "depth" in self.targets.names:
            metrics["depth_estimate"] = clean_estimate[:, self.targets.slice("depth")]
            metrics["estimate_rows"] = instant_mask.nonzero()[:, 0]
            metrics["estimate_frames"] = frame_count

        if self.optical_flow_loss is not None:
            flow_slice = self.targets.slice("optical_flow")
            flow_metrics = self.optical_flow_loss(
                clean_estimate[:, flow_slice], targets_flat[instant_mask][:, flow_slice], valid_flat
            )
            metrics.update(flow_metrics)
            flow_total = flow_metrics["loss_optical_flow"]

        return metrics, geometry_total, flow_total

    def compute_loss(
        self,
        future_rgb: torch.Tensor,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        future_context_emb: Optional[torch.Tensor] = None,
        cfg_dropout_prob: float = 0.1,
        future_geometry: Optional[torch.Tensor] = None,
        geometry_valid: Optional[torch.Tensor] = None,
        future_optical_flow: Optional[torch.Tensor] = None,
        future_ego_motion: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute MeanFlow, image-space (edge + SSIM), temporal, geometry, and flow losses."""
        metrics: dict[str, torch.Tensor] = {}
        if future_rgb.dim() == 4:
            future_rgb = future_rgb.unsqueeze(1)

        frame_count = min(num_frames, future_rgb.size(1), self.num_predict_frames)
        targets, geometry_valid = assemble_world_targets(
            self.targets,
            future_rgb=future_rgb,
            num_frames=frame_count,
            future_geometry=future_geometry,
            geometry_valid=geometry_valid,
            future_optical_flow=future_optical_flow,
        )
        batch_size, frame_count, channel_count, height, width = targets.shape
        device = targets.device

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

        cfg_drop_mask = (
            torch.rand(batch_size, device=device) < cfg_dropout_prob
            if self.training and cfg_dropout_prob > 0
            else None
        )
        frame_conditions = self._create_all_frame_contexts(
            text_emb,
            frame_count,
            world_video_query_hiddens,
            per_frame_contexts=per_frame_contexts,
            cfg_drop_mask=cfg_drop_mask,
        )
        targets_flat = targets.reshape(batch_size * frame_count, channel_count, height, width)

        if self.dino_encoder is not None:
            rgb_pixels = self._to_pixels(
                future_rgb[:, :frame_count].reshape(batch_size * frame_count, 3, height, width)
            )
            rows = height // self.dit_rgb.patch_size
            cols = width // self.dit_rgb.patch_size
            dino_targets = self.dino_encoder(rgb_pixels, rows, cols)  # [N, P, 384]
            flow_out = self.mean_flow.loss_pair(
                self.pair_velocity_fn(frame_conditions),
                targets_flat,
                dino_targets,
                self.channel_weights,
                dino_weight=self.dino_loss_weight,
            )
            metrics["loss_dino_flow"] = flow_out["dino_mse"]
        else:
            flow_out = self.mean_flow.loss(
                self.velocity_fn(frame_conditions), targets_flat, self.channel_weights
            )
        predicted_velocity = flow_out["prediction"]
        metrics["loss_rgb_flow"] = flow_out["loss"]
        metrics["loss_rgb_flow_mse"] = flow_out["mse"]

        instant_mask = flow_out["t"] == flow_out["r"]
        clean_estimate = None
        if bool(instant_mask.any()):
            start_time = flow_out["r"][instant_mask].view(-1, 1, 1, 1)
            clean_estimate = (
                flow_out["z_r"][instant_mask] + (1.0 - start_time) * predicted_velocity[instant_mask]
            )

        edge_loss, ssim_loss = self._compute_image_space_losses(
            clean_estimate, targets_flat, instant_mask, ssim_weight=ssim_weight, device=device
        )
        metrics["loss_rgb_edge"] = edge_loss
        metrics["loss_rgb_ssim"] = ssim_loss

        aux_metrics, geometry_total, flow_total = self._compute_auxiliary_losses(
            clean_estimate,
            targets_flat,
            instant_mask,
            geometry_valid,
            batch_size=batch_size,
            frame_count=frame_count,
            height=height,
            width=width,
            device=device,
        )
        metrics.update(aux_metrics)

        ego_total = torch.tensor(0.0, device=device)
        if self.ego_motion_head is not None:
            pred_ego = self.ego_motion_head(frame_conditions).view(batch_size, frame_count, 6)
            metrics["ego_motion_pred"] = pred_ego
            if future_ego_motion is not None:
                ego_total = F.smooth_l1_loss(
                    pred_ego, future_ego_motion[:, :frame_count].float(), beta=0.05
                )
                metrics["loss_ego_motion"] = ego_total

        temporal_loss = torch.tensor(0.0, device=device)
        if temporal_weight > 0 and frame_count >= 2:
            temporal_loss = F_func_temporal(
                predicted_velocity.view(batch_size, frame_count, channel_count, height, width)
            )
        metrics["loss_rgb_temporal"] = temporal_loss

        metrics["loss_rgb_total"] = (
            flow_out["loss"]
            + RGB_EDGE_LOSS_WEIGHT * edge_loss
            + ssim_weight * ssim_loss
            + temporal_weight * temporal_loss
            + self.geometry_loss_weight * geometry_total
            + self.optical_flow_loss_weight * flow_total
            + self.ego_motion_loss_weight * ego_total
        )
        return metrics

    @torch.no_grad()
    def predict_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
        frame_encoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Generate future frames autoregressively with a sliding window of ``context_window`` frames."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels

        if frame_encoder is None or frame_count == 1:
            cond = self._create_all_frame_contexts(
                text_emb,
                frame_count,
                world_video_query_hiddens,
                frame_offset=frame_offset,
            )
            cond_null = None
            if guidance_scale > 1.0:
                cond_null = self._create_all_frame_contexts(
                    text_emb,
                    frame_count,
                    world_video_query_hiddens,
                    frame_offset=frame_offset,
                    cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
                )
            noise = torch.randn(
                batch_size * frame_count, out_channels, height, width, device=text_emb.device
            )
            if self.dino_encoder is not None:
                p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
                dino_noise = torch.randn(
                    batch_size * frame_count, p_count, self.targets.dino_dim, device=text_emb.device
                )
                frames, _ = self.mean_flow.sample_pair(
                    self.pair_velocity_fn(cond, cond_null, guidance_scale),
                    noise,
                    dino_noise,
                    step_count,
                )
            else:
                frames = self.mean_flow.sample(
                    self.velocity_fn(cond, cond_null, guidance_scale), noise, step_count
                )
            return frames.view(batch_size, frame_count, out_channels, height, width)

        window_emb = text_emb
        tokens_per_frame: int | None = None
        generated: list[torch.Tensor] = []
        for step_idx in range(frame_count):
            wv_step = (
                world_video_query_hiddens[:, step_idx : step_idx + 1]
                if world_video_query_hiddens is not None
                and step_idx < world_video_query_hiddens.size(1)
                else None
            )
            cond = self._create_all_frame_contexts(
                window_emb,
                1,
                wv_step,
                frame_offset=frame_offset + step_idx,
            )
            cond_null = None
            if guidance_scale > 1.0:
                cond_null = self._create_all_frame_contexts(
                    window_emb,
                    1,
                    wv_step,
                    frame_offset=frame_offset + step_idx,
                    cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
                )
            noise = torch.randn(batch_size, out_channels, height, width, device=text_emb.device)
            if self.dino_encoder is not None:
                p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
                dino_noise = torch.randn(batch_size, p_count, self.targets.dino_dim, device=text_emb.device)
                pred, _ = self.mean_flow.sample_pair(
                    self.pair_velocity_fn(cond, cond_null, guidance_scale),
                    noise,
                    dino_noise,
                    step_count,
                )
            else:
                pred = self.mean_flow.sample(
                    self.velocity_fn(cond, cond_null, guidance_scale), noise, step_count
                )
            generated.append(pred)
            if step_idx + 1 < frame_count and self.targets.has_rgb:
                next_tokens = frame_encoder(pred[:, : self.rgb_channels])
                if tokens_per_frame is None:
                    tokens_per_frame = next_tokens.size(1)
                combined = torch.cat([window_emb, next_tokens], dim=1)
                max_tokens = self.context_window * tokens_per_frame
                window_emb = combined[:, -max_tokens:]
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def predict_n_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        n_hypotheses: int = 1,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_hypotheses`` stochastic world-model futures ``[B, N, F, C, H, W]``."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels

        cond = self._create_all_frame_contexts(
            text_emb,
            frame_count,
            world_video_query_hiddens,
            frame_offset=frame_offset,
        )
        cond_rep = (
            cond.view(batch_size, frame_count, -1)
            .unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1)
            .reshape(batch_size * n_hypotheses * frame_count, -1)
        )
        cond_null = None
        if guidance_scale > 1.0:
            cnull = self._create_all_frame_contexts(
                text_emb,
                frame_count,
                world_video_query_hiddens,
                frame_offset=frame_offset,
                cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
            )
            cond_null = (
                cnull.view(batch_size, frame_count, -1)
                .unsqueeze(1)
                .expand(batch_size, n_hypotheses, frame_count, -1)
                .reshape(batch_size * n_hypotheses * frame_count, -1)
            )
        noise = torch.randn(
            batch_size * n_hypotheses * frame_count,
            out_channels,
            height,
            width,
            device=text_emb.device,
        )
        frames = self.mean_flow.sample(
            self.velocity_fn(cond_rep, cond_null, guidance_scale), noise, step_count
        )
        result: dict[str, torch.Tensor] = {
            "frames": frames.view(
                batch_size, n_hypotheses, frame_count, out_channels, height, width
            )
        }
        if self.ego_motion_head is not None:
            ego = (
                self.ego_motion_head(cond)
                .view(batch_size, 1, frame_count, 6)
                .expand(batch_size, n_hypotheses, frame_count, 6)
                .clone()
            )
            result["ego_motion"] = ego
        return result


VisualDiTPredictor = RGBFramePredictor
