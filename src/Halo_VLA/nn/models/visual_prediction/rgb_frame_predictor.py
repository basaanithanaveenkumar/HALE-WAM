"""Future-frame prediction with a Diffusion Transformer trained with MeanFlow.

Each predicted frame gets its own conditioning vector: a query (the decoder's hidden state at
``<halo_world_video>``, or a learned per-frame token) cross-attends to the context embedding, then
a frame-index embedding is added. Unpooled spatial + action tokens are cross-attended at the DiT
midpoint, temporal self-attention couples predicted frames, and per-modality lightweight heads
refine each output modality. The DiT learns the average velocity ``u(z_r, r, t)`` from a
Gaussian-perturbed spatial prior (or noise) to the target frame.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from Halo_VLA.losses.composite.visual_prediction_loss import (
    _ssim_loss,
    make_dit_config,
)
from Halo_VLA.losses.objectives.geometry_loss import GeometryLoss
from Halo_VLA.losses.objectives.motion_weighted_loss import MotionWeightedLoss
from Halo_VLA.losses.objectives.multi_scale_derivative_loss import MultiScaleDerivativeLoss
from Halo_VLA.losses.objectives.optical_flow_loss import OpticalFlowLoss
from Halo_VLA.losses.objectives.temporal_gradient_loss import TemporalGradientMatchingLoss
from Halo_VLA.nn.blocks.heads import (
    DinoLatentPixelDecoder,
    EgoMotionHead,
    LatentSpatialPrior,
    MultiCameraEgoMotionHead,
)
from Halo_VLA.nn.layers.embeddings.ego_motion_embedder import EgoMotionEmbedder
from Halo_VLA.nn.layers.projections.dino_pca_projector import DinoPcaProjector
from Halo_VLA.nn.layers.upsampling.dy_sample import DySample
from Halo_VLA.nn.models.backbones import DiT
from Halo_VLA.nn.models.visual_prediction.dino_target_encoder import DinoTargetEncoder
from Halo_VLA.nn.models.visual_prediction.frame_target_assembler import (
    assemble_world_targets,
    build_sliding_context_windows,
)
from Halo_VLA.nn.models.visual_prediction.mean_flow import MeanFlow, PairVelocityFn, VelocityFn
from Halo_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets

RGB_EDGE_LOSS_WEIGHT = 0.1
MIN_AUX_SNR_R = 0.25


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
        """Initialize the DiT predictor, conditioning cross-attention, and loss heads."""
        super().__init__()
        self.config = config
        self.num_predict_frames = num_predict_frames
        self.context_window = max(1, int(getattr(config, "world_model_context_window", 2)))
        self.mean_flow = MeanFlow.from_config(config)
        self.dino_alignment = str(getattr(config, "dit_dino_alignment", "repa"))
        self.decoder_type = str(getattr(config, "dit_decoder_type", "patch_linear"))
        self.uses_dino_latent_dit = self.decoder_type == "dino_latent_decoder"
        self.uses_dino_latent_flow = self.decoder_type == "dino_latent_flow"
        self.num_world_tokens_per_frame = max(1, int(getattr(config, "num_world_tokens_per_frame", 1)))
        self.timestep_shift = float(getattr(config, "dit_timestep_shift", 1.0))
        self.cfg_dropout_prob = float(getattr(config, "dit_cfg_dropout_prob", 0.0))
        self.prior_bridge = bool(getattr(config, "world_model_prior_bridge", True))
        self.prior_std = float(getattr(config, "world_model_prior_std", 1.0))

        context_dim = config.emb_dim

        self.targets = WorldModelTargets(getattr(config, "world_model_targets", ("rgb",)))
        self.rgb_channels = self.targets.rgb_channels
        self.geometry_channels = self.targets.channels - self.rgb_channels
        modality_slices = {
            name: (self.targets.slice(name).start, self.targets.slice(name).stop)
            for name in self.targets.spatial_names
        }
        self.dino_pixel_decoder: DinoLatentPixelDecoder | None = None
        self.dino_pca: DinoPcaProjector | None = None
        if self.uses_dino_latent_flow:
            dino_raw_dim = max(1, int(self.targets.dino_dim))
            pca_dim = min(dino_raw_dim, max(1, int(getattr(config, "dit_dino_pca_dim", 128))))
            t_stack = max(1, int(getattr(config, "dit_dino_temporal_stack", 1)))
            self.dino_pca = DinoPcaProjector(dino_raw_dim, pca_dim, temporal_stack=t_stack)
            latent_ch = self.dino_pca.out_channels
            dit_cfg = make_dit_config(config, latent_ch, latent_ch, dino_dim=0, modality_slices={})
            dit_cfg.dit_patch_size = 1
            dit_cfg.dit_max_resolution = max(16, int(getattr(config, "dit_max_resolution", 32)))
            dit_cfg.dit_spatial_highway_channels = 0
            dit_cfg.dit_decoder_type = "patch_linear"
            dit_cfg.dit_modality_decoders = False
            self.dit_rgb = DiT(dit_cfg)
        elif self.uses_dino_latent_dit:
            dino_dim = max(1, int(self.targets.dino_dim))
            dit_cfg = make_dit_config(
                config,
                dino_dim,
                dino_dim,
                dino_dim=0,
                modality_slices={},
            )
            dit_cfg.dit_patch_size = 1
            dit_cfg.dit_max_resolution = 16
            dit_cfg.dit_spatial_highway_channels = 0
            dit_cfg.dit_decoder_type = "patch_linear"
            dit_cfg.dit_modality_decoders = False
            self.dit_rgb = DiT(dit_cfg)
            self.dino_pixel_decoder = DinoLatentPixelDecoder(
                dino_dim,
                self.targets.channels,
                modality_slices=modality_slices,
                highway_channels=int(getattr(config, "dit_spatial_highway_channels", 3)),
                highway_gate_init=float(getattr(config, "dit_spatial_highway_gate_init", 0.1)),
                upsampler=str(getattr(config, "dit_upsampler", "bilinear")),
            )
        else:
            self.dit_rgb = DiT(
                make_dit_config(
                    config,
                    self.targets.channels,
                    self.targets.channels,
                    dino_dim=self.targets.dino_dim,
                    modality_slices=modality_slices,
                )
            )
        self.dino_loss_weight = float(getattr(config, "dino_loss_weight", 1.0))
        self.dino_precompute = bool(getattr(config, "dino_precompute", False))
        self.dino_encoder: DinoTargetEncoder | None = (
            DinoTargetEncoder(
                model_name=getattr(config, "dino_model_name", "vit_small_patch14_dinov2"),
                pretrained=bool(getattr(config, "dino_pretrained", True)),
                img_size=int(getattr(config, "img_size", 224)),
            )
            if (self.targets.has_dino and not self.dino_precompute)
            else None
        )

        self.prior_head: LatentSpatialPrior | None = (
            LatentSpatialPrior(context_dim, self.targets.channels)
            if (self.prior_bridge and self.targets.channels > 0)
            else None
        )
        self.register_buffer("_train_steps", torch.zeros((), dtype=torch.long), persistent=False)
        self._step_counter: int = 0

        self.geometry_loss: GeometryLoss | None = self._build_geometry_loss(config)
        self.geometry_loss_weight = getattr(config, "geometry_loss_weight", 1.0)
        self.depth_residual_loss_weight = float(getattr(config, "depth_residual_loss_weight", 1.0))
        self.depth_temporal_weight = float(getattr(config, "depth_temporal_weight", 0.0))
        self.depth_temporal_loss = TemporalGradientMatchingLoss()
        self.rgb_edge_loss = MultiScaleDerivativeLoss(levels=4, laplacian=True)
        self.rgb_edge_loss_weight = float(getattr(config, "rgb_multiscale_weight", RGB_EDGE_LOSS_WEIGHT))
        motion_alpha = float(getattr(config, "world_model_motion_loss_alpha", 0.0))
        motion_tau = float(getattr(config, "world_model_motion_loss_tau", 0.15))
        self.motion_loss: MotionWeightedLoss | None = (
            MotionWeightedLoss(alpha=motion_alpha, tau=motion_tau) if motion_alpha > 0.0 else None
        )
        self.optical_flow_loss: OpticalFlowLoss | None = self._build_optical_flow_loss(config)
        self.optical_flow_loss_weight = getattr(config, "optical_flow_loss_weight", 1.0)

        self.ego_motion_enabled = bool(getattr(config, "ego_motion_enabled", False))
        self.ego_motion_loss_weight = getattr(config, "ego_motion_loss_weight", 0.5)
        self.ego_motion_condition_dit = bool(getattr(config, "ego_motion_condition_dit", False))
        self.ego_motion_all_cameras = bool(getattr(config, "ego_motion_all_cameras", False))
        self.ego_motion_num_cameras = int(getattr(config, "ego_motion_num_cameras", 3))
        self.ego_motion_head: EgoMotionHead | None = (
            EgoMotionHead(context_dim, hidden_dim=max(128, context_dim // 2))
            if self.ego_motion_enabled
            else None
        )
        self.ego_motion_embedder: EgoMotionEmbedder | None = (
            EgoMotionEmbedder(6, context_dim, hidden_dim=max(128, context_dim // 2))
            if self.ego_motion_enabled and self.ego_motion_condition_dit
            else None
        )
        self.all_camera_ego_motion_head: MultiCameraEgoMotionHead | None = (
            MultiCameraEgoMotionHead(
                context_dim,
                num_cameras=self.ego_motion_num_cameras,
                hidden_dim=max(128, context_dim // 2),
            )
            if self.ego_motion_enabled and self.ego_motion_all_cameras
            else None
        )

        weights = self.targets.flow_weights(getattr(config, "rgb_flow_weight", 0.25))
        if weights is not None:
            self.register_buffer("channel_weights", weights, persistent=False)
        else:
            self.channel_weights = None

        self.world_action_tokens = nn.Parameter(torch.empty(num_predict_frames, context_dim))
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

    @property
    def uses_joint_dino_flow(self) -> bool:
        """True when DINOv2 targets are sampled/trained as a joint noisy input stream."""
        return self.targets.has_dino and self.dino_alignment == "joint_flow"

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
        world_video_query_hiddens: torch.Tensor | None,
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
        if self.num_world_tokens_per_frame > 1 and world_video_query_hiddens.size(1) >= num_frames * self.num_world_tokens_per_frame:
            raw_q = world_video_query_hiddens[:, : num_frames * self.num_world_tokens_per_frame]
            hiddens = raw_q.view(batch_size, num_frames, self.num_world_tokens_per_frame, -1).mean(dim=2)
            query_count = num_frames
        else:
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
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        per_frame_contexts: torch.Tensor | None = None,
        cfg_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build conditioning vectors ``[B * num_frames, emb_dim]`` in one batched call."""
        batch_size = text_emb.size(0)
        queries = self._build_frame_queries(
            batch_size, num_frames, frame_offset, world_video_query_hiddens
        )
        flattened_batch = batch_size * num_frames
        queries_flat = queries.reshape(flattened_batch, 1, -1)

        if per_frame_contexts is not None:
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

    def _build_spatial_action_tokens(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        *,
        per_frame_contexts: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble unpooled spatial + action tokens ``[B * num_frames, L_ctx, emb_dim]``."""
        batch_size = text_emb.size(0)
        flattened_batch = batch_size * num_frames
        if per_frame_contexts is not None:
            seq = per_frame_contexts[:, :num_frames].reshape(
                flattened_batch, per_frame_contexts.size(2), -1
            )
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            seq = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, text_seq.size(1), -1)
            )
        if action_hiddens is not None and action_hiddens.numel() > 0:
            act_seq = (
                action_hiddens.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, action_hiddens.size(1), -1)
            )
            seq = torch.cat([seq, act_seq.to(seq.dtype)], dim=1)
        return seq

    def build_spatial_prior(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        height: int,
        width: int,
        *,
        per_frame_contexts: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Predict spatial bridge prior mean ``[B * num_frames, C, H, W]`` or ``None``."""
        if self.prior_head is None:
            return None
        batch_size = text_emb.size(0)
        flattened_batch = batch_size * num_frames
        if per_frame_contexts is not None:
            tok = per_frame_contexts[:, :num_frames].reshape(
                flattened_batch, per_frame_contexts.size(2), -1
            )
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            tok = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, text_seq.size(1), -1)
            )
        return self.prior_head(tok, height, width)

    def velocity_fn(
        self,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
        repa_capture: dict[str, torch.Tensor] | None = None,
    ) -> VelocityFn:
        """Return ``u(z, r, t)`` for fixed conditioning ``cond [N, emb_dim]``."""

        def velocity(z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            want_repa = (
                repa_capture is not None
                and self.dit_rgb.repa_projector is not None
                and torch.is_grad_enabled()
                and not torch._C._functorch.is_functorch_wrapped_tensor(z)
            )
            out = self.dit_rgb(
                z,
                r,
                cond.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
                return_repa=want_repa,
            )
            if want_repa and isinstance(out, tuple):
                conditional, repa_feat = out
                repa_capture["feat"] = repa_feat
            else:
                conditional = out
            if cond_null is None or guidance_scale <= 1.0:
                return conditional
            unconditional = self.dit_rgb(
                z,
                r,
                cond_null.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            return unconditional + guidance_scale * (conditional - unconditional)

        return velocity

    def pair_velocity_fn(
        self,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
    ) -> PairVelocityFn:
        """Return joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``."""

        def velocity(
            z_s: torch.Tensor, z_d: torch.Tensor, r: torch.Tensor, t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cond_s, cond_d = self.dit_rgb(
                z_s,
                r,
                cond.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            if cond_null is None or guidance_scale <= 1.0:
                return cond_s, cond_d
            unc_s, unc_d = self.dit_rgb(
                z_s,
                r,
                cond_null.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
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
        bf, p_count, dino_raw_dim = dino_targets.shape
        side = max(1, int(round(p_count**0.5)))
        # Step 1: normalize + PCA-project clean DINOv2 patch targets.
        pca_tokens = self.dino_pca(dino_targets)  # (B*F, P, pca_dim)
        pca_grid = pca_tokens.transpose(1, 2).reshape(bf, self.dino_pca.out_dim, side, side)  # (B*F, pca_dim, S, S)
        # Step 2: optional temporal stacking (e.g. 4 x 128 -> 512 channels per latent group).
        if self.dino_pca.temporal_stack > 1:
            seq = pca_grid.reshape(batch_size, frame_count, self.dino_pca.out_dim, side, side)  # (B, F, pca_dim, S, S)
            stacked = self.dino_pca.stack_temporal(seq)  # (B, G, s*pca_dim, S, S)
            groups = stacked.shape[1]
            clean_latents = stacked.reshape(batch_size * groups, self.dino_pca.out_channels, side, side)  # (B*G, C_lat, S, S)
            cond_lat = frame_conditions.reshape(batch_size, frame_count, -1).reshape(batch_size, groups, self.dino_pca.temporal_stack, -1).mean(dim=2).reshape(batch_size * groups, -1)  # (B*G, D)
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
            clean_latents = pca_grid  # (B*F, pca_dim, S, S)
            cond_lat = frame_conditions  # (B*F, D)
            ctx_lat = context_tokens  # (B*F, L_ctx, D)
            eff_frames = frame_count

        # Step 3: sample uniform sigma with optional timestep shift s*sigma / (1 + (s-1)*sigma).
        n_lat = clean_latents.shape[0]
        u = torch.rand(n_lat, device=device, dtype=torch.float32)  # (B*G,)
        shift = self.timestep_shift
        sigma = (shift * u) / (1.0 + (shift - 1.0) * u)  # (B*G,)
        sigma_4d = sigma.view(-1, 1, 1, 1)  # (B*G, 1, 1, 1)
        noise = torch.randn_like(clean_latents, dtype=torch.float32)  # (B*G, C_lat, S, S)
        noisy = (1.0 - sigma_4d) * clean_latents.float() + sigma_4d * noise  # (B*G, C_lat, S, S)
        target_velocity = noise - clean_latents.float()  # (B*G, C_lat, S, S)

        # Step 4: predict velocity with DiT (zero pixel decoder, zero auxiliary cosine loss).
        repa_cap: dict[str, torch.Tensor] = {}
        pred_velocity = self.dit_rgb(
            noisy.to(dtype=cond_lat.dtype),
            sigma.to(dtype=cond_lat.dtype),
            cond_lat,
            interval=torch.zeros_like(sigma, dtype=cond_lat.dtype),
            context_tokens=ctx_lat,
            num_frames=eff_frames,
        )  # (B*G, C_lat, S, S)
        loss_dino = F.mse_loss(pred_velocity.float(), target_velocity)  # ()
        zero = torch.zeros((), device=device, dtype=torch.float32)
        metrics: dict[str, Any] = {
            "loss_dino": loss_dino,
            "loss_rgb_flow": loss_dino,
            "loss_rgb_flow_mse": loss_dino.detach(),
            "loss_rgb": zero,
            "loss_rgb_edge": zero,
            "loss_rgb_ssim": zero,
            "loss_rgb_temporal": zero,
            "loss_rgb_total": loss_dino,
            "dit_intermediate_features": repa_cap.get("feat", pred_velocity.detach()),
        }
        return metrics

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
        side = max(1, int(round(p_count ** 0.5)))
        dino_grid = dino_targets.transpose(1, 2).reshape(bf, dino_dim, side, side)  # (B*F, dino_dim, S, S)

        flow_out = self.mean_flow.loss(
            self.velocity_fn(
                frame_conditions,
                context_tokens=context_tokens,
                num_frames=frame_count,
            ),
            dino_grid,
        )
        # Reconstruct single-step clean DINOv2 latent estimate and decode to pixels/depth.
        est_dino = flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * flow_out["prediction"]  # (B*F, dino_dim, S, S)
        assert self.dino_pixel_decoder is not None
        pred_pixels = self.dino_pixel_decoder(
            est_dino, height=height, width=width, present_frame=highway_flat
        )  # (B*F, C, H, W)

        rgb_l1 = torch.tensor(0.0, device=device)
        edge_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        if self.targets.has_rgb:
            rgb_pred = pred_pixels[:, : self.rgb_channels].float()  # (B*F, 3, H, W)
            rgb_tgt = targets_flat[:, : self.rgb_channels].float()  # (B*F, 3, H, W)
            if self.motion_loss is not None and highway_flat is not None:
                rgb_l1 = self.motion_loss(
                    rgb_pred, rgb_tgt, highway_flat[:, : self.rgb_channels].float()
                )
            else:
                rgb_l1 = F.l1_loss(rgb_pred, rgb_tgt)
            mask_all = torch.ones(bf, dtype=torch.bool, device=device)
            edge_loss, ssim_loss = self._compute_image_space_losses(
                pred_pixels, targets_flat, mask_all, ssim_weight=ssim_weight, device=device
            )

        depth_loss = torch.tensor(0.0, device=device)
        if self.targets.has_depth:
            d_slice = self.targets.slice("depth")
            d_pred = pred_pixels[:, d_slice].float()  # (B*F, 1, H, W)
            d_tgt = targets_flat[:, d_slice].float()  # (B*F, 1, H, W)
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

    def _compute_image_space_losses(
        self,
        clean_estimate: torch.Tensor | None,
        targets_flat: torch.Tensor,
        snr_mask: torch.Tensor,
        *,
        ssim_weight: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-scale derivative edge loss and SSIM on high-SNR instantaneous RGB estimates."""
        edge_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        if clean_estimate is None or not self.targets.has_rgb:
            return edge_loss, ssim_loss

        pred_pixels = self._to_pixels(clean_estimate[:, : self.rgb_channels])
        target_pixels = self._to_pixels(targets_flat[snr_mask][:, : self.rgb_channels])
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
        pair_mask = instant_2d[:, 1:] & instant_2d[:, :-1] & (r_2d[:, 1:] >= MIN_AUX_SNR_R) & (r_2d[:, :-1] >= MIN_AUX_SNR_R)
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
            torch.rand(batch_size, device=device) < drop_p
            if self.training and drop_p > 0.0
            else None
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
            ego_emb = self.ego_motion_embedder(pred_ego_flat).to(dtype=frame_conditions.dtype)
            frame_conditions = frame_conditions + ego_emb
        context_tokens = self._build_spatial_action_tokens(
            text_emb,
            frame_count,
            per_frame_contexts=per_frame_contexts,
            action_hiddens=action_hiddens,
        )
        x_prior = self.build_spatial_prior(
            text_emb, frame_count, height, width, per_frame_contexts=per_frame_contexts
        )
        targets_flat = targets.reshape(batch_size * frame_count, channel_count, height, width)

        dino_targets: torch.Tensor | None = None
        if self.targets.has_dino:
            if future_dino_targets is not None:
                dino_dim = self.targets.dino_dim
                dino_targets = (
                    future_dino_targets[:, :frame_count]
                    .reshape(batch_size * frame_count, -1, dino_dim)
                    .to(device=device, dtype=torch.float32)
                )
            elif self.dino_encoder is not None:
                rgb_pixels = self._to_pixels(
                    future_rgb[:, :frame_count].reshape(batch_size * frame_count, 3, height, width)
                )
                rows = height // self.dit_rgb.patch_size
                cols = width // self.dit_rgb.patch_size
                dino_targets = self.dino_encoder(rgb_pixels, rows, cols)

        if self.uses_dino_latent_flow and dino_targets is not None:
            return self._compute_dino_latent_flow_loss(
                dino_targets,
                frame_conditions,
                context_tokens,
                batch_size=batch_size,
                frame_count=frame_count,
                device=device,
            )
        if self.uses_dino_latent_dit and dino_targets is not None:
            return self._compute_dino_latent_loss(
                dino_targets,
                targets_flat,
                frame_conditions,
                context_tokens,
                highway_flat,
                geometry_valid,
                frame_count=frame_count,
                height=height,
                width=width,
                ssim_weight=ssim_weight,
                device=device,
            )

        repa_capture: dict[str, torch.Tensor] = {}
        if self.uses_joint_dino_flow and dino_targets is not None:
            flow_out = self.mean_flow.loss_pair(
                self.pair_velocity_fn(
                    frame_conditions,
                    highway_frames=highway_flat,
                    context_tokens=context_tokens,
                    num_frames=frame_count,
                ),
                targets_flat,
                dino_targets,
                self.channel_weights,
                dino_weight=self.dino_loss_weight,
                x_prior=x_prior,
                prior_std=self.prior_std,
                step=step_val,
            )
            metrics["loss_dino_flow"] = flow_out["dino_mse"]
        else:
            flow_out = self.mean_flow.loss(
                self.velocity_fn(
                    frame_conditions,
                    highway_frames=highway_flat,
                    context_tokens=context_tokens,
                    num_frames=frame_count,
                    repa_capture=repa_capture if dino_targets is not None else None,
                ),
                targets_flat,
                self.channel_weights,
                x_prior=x_prior,
                prior_std=self.prior_std,
                step=step_val,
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
            est_inst_all = (
                flow_out["z_r"][instant_mask] + (1.0 - start_all) * predicted_velocity[instant_mask]
            )
            metrics["depth_estimate"] = est_inst_all[:, self.targets.slice("depth")]
            metrics["estimate_rows"] = instant_mask.nonzero()[:, 0]
            metrics["estimate_frames"] = frame_count

        snr_mask = instant_mask & (flow_out["r"] >= MIN_AUX_SNR_R)
        clean_snr = None
        snr_scale = targets_flat.new_zeros(())
        if bool(snr_mask.any()):
            r_snr = flow_out["r"][snr_mask]
            snr_scale = r_snr.float().pow(2).mean()
            start_time = r_snr.view(-1, 1, 1, 1)
            clean_snr = flow_out["z_r"][snr_mask] + (1.0 - start_time) * predicted_velocity[snr_mask]

        edge_loss, ssim_loss = self._compute_image_space_losses(
            clean_snr, targets_flat, snr_mask, ssim_weight=ssim_weight, device=device
        )
        edge_loss = edge_loss * snr_scale
        ssim_loss = ssim_loss * snr_scale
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
        if (
            self.motion_loss is not None
            and self.targets.has_rgb
            and clean_snr is not None
            and highway_flat is not None
        ):
            motion_rgb_loss = (
                self.motion_loss(
                    clean_snr[:, : self.rgb_channels].float(),
                    targets_flat[snr_mask][:, : self.rgb_channels].float(),
                    highway_flat[snr_mask][:, : self.rgb_channels].float(),
                )
                * snr_scale
            )
            metrics["loss_rgb_motion"] = motion_rgb_loss

        aux_metrics, geometry_total, flow_total = self._compute_auxiliary_losses(
            clean_snr,
            targets_flat,
            snr_mask,
            geometry_valid,
            batch_size=batch_size,
            frame_count=frame_count,
            height=height,
            width=width,
            device=device,
        )
        geometry_total = geometry_total * snr_scale
        flow_total = flow_total * snr_scale
        metrics.update(aux_metrics)

        ego_total = torch.tensor(0.0, device=device)
        if self.ego_motion_head is not None:
            if pred_ego_flat is None:
                pred_ego_flat = self.ego_motion_head(raw_frame_conditions)
            pred_ego = pred_ego_flat.view(batch_size, frame_count, 6)
            metrics["ego_motion_pred"] = pred_ego
            if future_ego_motion is not None:
                ego_total = F.smooth_l1_loss(
                    pred_ego, future_ego_motion[:, :frame_count].float(), beta=0.05
                )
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
                    pred_all_cam[:, :n_cam, :n_fr],
                    tgt_all[:, :n_cam, :n_fr],
                    beta=0.05,
                )
                metrics["loss_all_camera_ego_motion"] = all_cam_loss
                ego_total = ego_total + all_cam_loss

        instant_2d = instant_mask.view(batch_size, frame_count)
        r_2d = flow_out["r"].view(batch_size, frame_count)
        est_all = (
            flow_out["z_r"] + (1.0 - flow_out["r"].view(-1, 1, 1, 1)) * predicted_velocity
        ).view(batch_size, frame_count, channel_count, height, width)

        temporal_loss = torch.tensor(0.0, device=device)
        if temporal_weight > 0 and frame_count >= 2 and self.targets.has_rgb:
            temporal_loss = self._masked_temporal_diff_loss(
                est_all[:, :, : self.rgb_channels],
                targets[:, :, : self.rgb_channels],
                instant_2d,
                r_2d,
            )
        metrics["loss_rgb_temporal"] = temporal_loss

        depth_res_loss = torch.tensor(0.0, device=device)
        if self.targets.has_depth_residual and clean_snr is not None:
            dr_slice = self.targets.slice("depth_residual")
            dr_pred = clean_snr[:, dr_slice].float()
            dr_tgt = targets_flat[snr_mask][:, dr_slice].float()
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
                est_all[:, :, d_slice],
                targets[:, :, d_slice],
                instant_2d,
                r_2d,
                valid_seq=geometry_valid,
            )
            metrics["loss_depth_temporal"] = depth_tgm_loss

        t_det = flow_out["r"].detach().view(-1, 1, 1, 1)
        est_all_det = flow_out["z_r"].detach() + (1.0 - t_det) * predicted_velocity.detach()
        if self.targets.has_depth and "loss_depth" not in metrics:
            s = self.targets.slice("depth")
            metrics["loss_depth"] = (est_all_det[:, s].float() - targets_flat[:, s].float()).abs().mean()
        if self.targets.has_depth_residual and "loss_depth_residual" not in metrics:
            s = self.targets.slice("depth_residual")
            metrics["loss_depth_residual"] = (est_all_det[:, s].float() - targets_flat[:, s].float()).abs().mean()
        if self.targets.has_normal and "loss_normal" not in metrics:
            s = self.targets.slice("normal")
            metrics["loss_normal"] = (est_all_det[:, s].float() - targets_flat[:, s].float()).abs().mean()
        if self.targets.has_optical_flow and "loss_optical_flow" not in metrics:
            s = self.targets.slice("optical_flow")
            metrics["loss_optical_flow"] = (est_all_det[:, s].float() - targets_flat[:, s].float()).abs().mean()

        metrics["loss_rgb_total"] = (
            flow_out["loss"]
            + self.dino_loss_weight * repa_loss
            + self.rgb_edge_loss_weight * edge_loss
            + ssim_weight * ssim_loss
            + motion_rgb_loss
            + temporal_weight * temporal_loss
            + self.geometry_loss_weight * geometry_total
            + self.depth_residual_loss_weight * depth_res_loss
            + self.depth_temporal_weight * depth_tgm_loss
            + self.optical_flow_loss_weight * flow_total
            + self.ego_motion_loss_weight * ego_total
        )
        metrics.update(self._collect_dysample_metrics())
        return metrics

    def _dino_latent_grid_side(self, height: int, width: int) -> tuple[int, int]:
        """Return the ``(rows, cols)`` DINOv2 latent grid shape for a pixel resolution."""
        patch = max(1, int(getattr(self.config, "dit_patch_size", 8)))
        return max(1, height // patch), max(1, width // patch)

    @torch.no_grad()
    def predict_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
        frame_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        present_frame: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate future frames autoregressively with a sliding window of ``context_window`` frames."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels
        highway_flat = None
        if present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None
            or self.dino_pixel_decoder is not None
            or self.motion_loss is not None
        ):
            hw = present_frame[:, None].expand(-1, frame_count, -1, -1, -1)
            highway_flat = hw.reshape(batch_size * frame_count, hw.size(2), hw.size(3), hw.size(4))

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
            context_tokens = self._build_spatial_action_tokens(
                text_emb, frame_count, action_hiddens=action_hiddens
            )
            x_prior = self.build_spatial_prior(text_emb, frame_count, height, width)
            noise = (
                None
                if self.uses_dino_latent_flow
                else self.mean_flow.draw_initial_noise(
                    (batch_size * frame_count, out_channels, height, width),
                    text_emb.device,
                    x_prior=x_prior,
                    prior_std=self.prior_std,
                )
            )
            if self.uses_dino_latent_flow:
                assert self.dino_pca is not None
                rows, cols = self._dino_latent_grid_side(height, width)
                eff_frames = max(1, frame_count // self.dino_pca.temporal_stack)
                latent_ch = self.dino_pca.out_channels
                dino_noise = torch.randn(
                    batch_size * eff_frames, latent_ch, rows, cols, device=text_emb.device
                )
                cond_lat = cond.reshape(batch_size, frame_count, -1)[:, :eff_frames].reshape(batch_size * eff_frames, -1)
                ctx_lat = context_tokens.reshape(batch_size, frame_count, context_tokens.size(1), -1)[:, :eff_frames].reshape(batch_size * eff_frames, context_tokens.size(1), -1) if context_tokens is not None else None
                latents = self.mean_flow.sample(
                    self.velocity_fn(cond_lat, cond_null, guidance_scale, context_tokens=ctx_lat, num_frames=eff_frames),
                    dino_noise,
                    step_count,
                )
                return latents.view(batch_size, eff_frames, latent_ch, rows, cols)
            if self.uses_dino_latent_dit:
                rows, cols = self._dino_latent_grid_side(height, width)
                dino_noise = torch.randn(
                    batch_size * frame_count, self.targets.dino_dim, rows, cols, device=text_emb.device
                )
                dino_latents = self.mean_flow.sample(
                    self.velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        context_tokens=context_tokens,
                        num_frames=frame_count,
                    ),
                    dino_noise,
                    step_count,
                )
                assert self.dino_pixel_decoder is not None
                frames = self.dino_pixel_decoder(
                    dino_latents, height=height, width=width, present_frame=highway_flat
                )
            elif self.uses_joint_dino_flow:
                p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
                dino_noise = torch.randn(
                    batch_size * frame_count, p_count, self.targets.dino_dim, device=text_emb.device
                )
                frames, _ = self.mean_flow.sample_pair(
                    self.pair_velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        highway_frames=highway_flat,
                        context_tokens=context_tokens,
                        num_frames=frame_count,
                    ),
                    noise,
                    dino_noise,
                    step_count,
                )
            else:
                frames = self.mean_flow.sample(
                    self.velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        highway_frames=highway_flat,
                        context_tokens=context_tokens,
                        num_frames=frame_count,
                    ),
                    noise,
                    step_count,
                )
            return frames.view(batch_size, frame_count, out_channels, height, width)

        window_emb = text_emb
        tokens_per_frame: int | None = None
        generated: list[torch.Tensor] = []
        highway_step = (
            present_frame
            if present_frame is not None
            and (
                self.dit_rgb.spatial_highway_embed is not None
                or self.dino_pixel_decoder is not None
            )
            else None
        )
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
            context_tokens = self._build_spatial_action_tokens(
                window_emb, 1, action_hiddens=action_hiddens
            )
            x_prior = self.build_spatial_prior(window_emb, 1, height, width)
            noise = self.mean_flow.draw_initial_noise(
                (batch_size, out_channels, height, width),
                text_emb.device,
                x_prior=x_prior,
                prior_std=self.prior_std,
            )
            if self.uses_dino_latent_flow:
                assert self.dino_pca is not None
                rows, cols = self._dino_latent_grid_side(height, width)
                eff_frames = max(1, frame_count // self.dino_pca.temporal_stack)
                latent_ch = self.dino_pca.out_channels
                dino_noise = torch.randn(
                    batch_size * eff_frames, latent_ch, rows, cols, device=text_emb.device
                )
                cond_lat = cond.reshape(batch_size, frame_count, -1)[:, :eff_frames].reshape(batch_size * eff_frames, -1)
                ctx_lat = context_tokens.reshape(batch_size, frame_count, context_tokens.size(1), -1)[:, :eff_frames].reshape(batch_size * eff_frames, context_tokens.size(1), -1) if context_tokens is not None else None
                latents = self.mean_flow.sample(
                    self.velocity_fn(cond_lat, cond_null, guidance_scale, context_tokens=ctx_lat, num_frames=eff_frames),
                    dino_noise,
                    step_count,
                )
                return latents.view(batch_size, eff_frames, latent_ch, rows, cols)
            if self.uses_dino_latent_dit:
                rows, cols = self._dino_latent_grid_side(height, width)
                dino_noise = torch.randn(
                    batch_size, self.targets.dino_dim, rows, cols, device=text_emb.device
                )
                dino_latents = self.mean_flow.sample(
                    self.velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        context_tokens=context_tokens,
                        num_frames=1,
                    ),
                    dino_noise,
                    step_count,
                )
                assert self.dino_pixel_decoder is not None
                pred = self.dino_pixel_decoder(
                    dino_latents, height=height, width=width, present_frame=highway_step
                )
            elif self.uses_joint_dino_flow:
                p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
                dino_noise = torch.randn(batch_size, p_count, self.targets.dino_dim, device=text_emb.device)
                pred, _ = self.mean_flow.sample_pair(
                    self.pair_velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        highway_frames=highway_step,
                        context_tokens=context_tokens,
                        num_frames=1,
                    ),
                    noise,
                    dino_noise,
                    step_count,
                )
            else:
                pred = self.mean_flow.sample(
                    self.velocity_fn(
                        cond,
                        cond_null,
                        guidance_scale,
                        highway_frames=highway_step,
                        context_tokens=context_tokens,
                        num_frames=1,
                    ),
                    noise,
                    step_count,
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
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
        present_frame: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_hypotheses`` stochastic world-model futures ``[B, N, F, C, H, W]``."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels

        highway_rep = None
        if present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None
            or self.dino_pixel_decoder is not None
        ):
            hw = present_frame[:, None, None].expand(-1, n_hypotheses, frame_count, -1, -1, -1)
            highway_rep = hw.reshape(
                batch_size * n_hypotheses * frame_count, hw.size(3), hw.size(4), hw.size(5)
            )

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
        ctx_tokens = self._build_spatial_action_tokens(
            text_emb, frame_count, action_hiddens=action_hiddens
        )
        ctx_rep = (
            ctx_tokens.view(batch_size, frame_count, ctx_tokens.size(1), -1)
            .unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1, -1)
            .reshape(batch_size * n_hypotheses * frame_count, ctx_tokens.size(1), -1)
        )
        x_prior_base = self.build_spatial_prior(text_emb, frame_count, height, width)
        x_prior_rep = (
            x_prior_base.view(batch_size, 1, frame_count, out_channels, height, width)
            .expand(batch_size, n_hypotheses, frame_count, out_channels, height, width)
            .reshape(batch_size * n_hypotheses * frame_count, out_channels, height, width)
            if x_prior_base is not None
            else None
        )
        noise = self.mean_flow.draw_initial_noise(
            (batch_size * n_hypotheses * frame_count, out_channels, height, width),
            text_emb.device,
            x_prior=x_prior_rep,
            prior_std=self.prior_std,
        )
        if self.uses_dino_latent_dit:
            rows, cols = self._dino_latent_grid_side(height, width)
            dino_noise = torch.randn(
                batch_size * n_hypotheses * frame_count,
                self.targets.dino_dim,
                rows,
                cols,
                device=text_emb.device,
            )  # (B*N*F, dino_dim, rows, cols)
            dino_latents = self.mean_flow.sample(
                self.velocity_fn(
                    cond_rep,
                    cond_null,
                    guidance_scale,
                    context_tokens=ctx_rep,
                    num_frames=frame_count,
                ),
                dino_noise,
                step_count,
            )  # (B*N*F, dino_dim, rows, cols)
            assert self.dino_pixel_decoder is not None
            frames = self.dino_pixel_decoder(
                dino_latents, height=height, width=width, present_frame=highway_rep
            )  # (B*N*F, C, H, W)
        elif self.uses_joint_dino_flow:
            p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
            dino_noise = torch.randn(
                batch_size * n_hypotheses * frame_count,
                p_count,
                self.targets.dino_dim,
                device=text_emb.device,
            )
            frames, _ = self.mean_flow.sample_pair(
                self.pair_velocity_fn(
                    cond_rep,
                    cond_null,
                    guidance_scale,
                    highway_frames=highway_rep,
                    context_tokens=ctx_rep,
                    num_frames=frame_count,
                ),
                noise,
                dino_noise,
                step_count,
            )
        else:
            frames = self.mean_flow.sample(
                self.velocity_fn(
                    cond_rep,
                    cond_null,
                    guidance_scale,
                    highway_frames=highway_rep,
                    context_tokens=ctx_rep,
                    num_frames=frame_count,
                ),
                noise,
                step_count,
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
        if self.all_camera_ego_motion_head is not None:
            all_cam_ego = (
                self.all_camera_ego_motion_head(cond)
                .view(batch_size, 1, frame_count, self.ego_motion_num_cameras, 6)
                .permute(0, 1, 3, 2, 4)
                .expand(batch_size, n_hypotheses, self.ego_motion_num_cameras, frame_count, 6)
                .clone()
            )
            result["all_camera_ego_motion"] = all_cam_ego
        return result


VisualDiTPredictor = RGBFramePredictor
