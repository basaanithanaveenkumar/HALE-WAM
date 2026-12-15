"""The DiT world model that predicts future frames (docs/world_model.md)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection

from .consistency_config import ConsistencyConfig
from .dit_config import DiTConfig


class WorldModelConfig(VLASection):
    """The DiT world model that predicts future frames (docs/world_model.md)."""

    ARGS = {"loss_weight": "visual_loss_weight", "num_predict_frames": "num_predict_frames",
            "perceptual_weight": "perceptual_weight", "ssim_weight": "ssim_weight",
            "temporal_weight": "temporal_weight", "targets": "world_model_targets"}
    OVERRIDES = {"enabled": "enable_visual_dit",
                 "rgb_flow_weight": "rgb_flow_weight", "geometry_loss_weight": "geometry_loss_weight",
                 "depth_loss_weight": "depth_loss_weight", "normal_loss_weight": "normal_loss_weight",
                 "consistency_loss_weight": "consistency_loss_weight",
                 "depth_multiscale_weight": "depth_multiscale_weight",
                 "normal_multiscale_weight": "normal_multiscale_weight", "multiscale_levels": "multiscale_levels",
                 "optical_flow_loss_weight": "optical_flow_loss_weight",
                 "optical_flow_smoothness_weight": "optical_flow_smoothness_weight",
                 "ego_motion_enabled": "ego_motion_enabled",
                 "ego_motion_loss_weight": "ego_motion_loss_weight",
                 "num_depth_hypotheses": "world_model_num_depth_hypotheses"}

    enabled: bool = True
    loss_weight: float | None = None       # None = HaloVLMConfig.visual_loss_weight (8.0)
    num_predict_frames: int = 5
    perceptual_weight: float = 0.1
    ssim_weight: float = 0.4
    temporal_weight: float = 0.0
    #: what the DiT predicts; RGB/normals optional (e.g. [depth] or [depth, optical_flow])
    targets: list[Literal["rgb", "depth", "normal", "optical_flow"]] = Field(
        default_factory=lambda: ["depth", "normal"]
    )
    rgb_flow_weight: float = 0.25
    geometry_loss_weight: float = 1.0
    depth_loss_weight: float = 1.0
    normal_loss_weight: float = 1.0
    consistency_loss_weight: float = 0.1
    depth_multiscale_weight: float = 0.5   # Depth-Pro-style derivative losses against blurred edges
    normal_multiscale_weight: float = 0.5
    multiscale_levels: int = 4
    optical_flow_loss_weight: float = 1.0
    optical_flow_smoothness_weight: float = 0.1
    ego_motion_enabled: bool = False
    ego_motion_loss_weight: float = 0.5
    num_depth_hypotheses: int = Field(1, ge=1)
    dit: DiTConfig = Field(default_factory=DiTConfig)
    consistency: ConsistencyConfig = Field(default_factory=ConsistencyConfig)
