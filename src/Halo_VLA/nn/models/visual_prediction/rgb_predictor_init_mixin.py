"""Initialization mixin for RGBFramePredictor submodules and loss modules."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from Halo_VLA.losses.composite.visual_prediction_loss import make_dit_config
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
from Halo_VLA.nn.models.backbones import DiT
from Halo_VLA.nn.models.visual_prediction.dino_target_encoder import DinoTargetEncoder

RGB_EDGE_LOSS_WEIGHT = 0.1


class RGBPredictorInitMixin:
    """Builds RGBFramePredictor submodules in identical order for bit-for-bit parity.

    Mixed into :class:`RGBFramePredictor`; attaches submodules directly on ``self`` so
    ``state_dict`` keys and RNG initialization order remain unchanged.
    """

    def _init_dit_backbone(
        self, config: Any, modality_slices: dict[str, tuple[int, int]], context_dim: int
    ) -> None:
        """Build the DiT backbone, optional DINO PCA/pixel decoder, encoder, and prior head."""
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
            dit_cfg = make_dit_config(config, dino_dim, dino_dim, dino_dim=0, modality_slices={})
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

    def _init_loss_modules(self, config: Any) -> None:
        """Build geometry, temporal, edge, motion-weighted, and optical-flow loss modules."""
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

    def _init_ego_motion_heads(self, config: Any, context_dim: int) -> None:
        """Build optional single- and multi-camera ego-motion prediction heads."""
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

    def _init_conditioning_layers(self, config: Any, num_predict_frames: int, context_dim: int) -> None:
        """Register channel weights, learned frame queries, cross-attention, and CFG null vector."""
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

    def _build_geometry_loss(self, config: Any) -> GeometryLoss | None:
        """Construct GeometryLoss when depth or surface-normal targets are enabled."""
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
        """Construct OpticalFlowLoss when optical-flow targets are enabled."""
        if not self.targets.has_optical_flow:
            return None
        return OpticalFlowLoss(
            flow_weight=1.0,
            smoothness_weight=getattr(config, "optical_flow_smoothness_weight", 0.1),
        )
