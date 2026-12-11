"""The DiT world model that predicts future frames (docs/world_model.md)."""

from __future__ import annotations

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection

from .dit_config import DiTConfig


class WorldModelConfig(VLASection):
    """The DiT world model that predicts future frames (docs/world_model.md)."""

    ARGS = {"loss_weight": "visual_loss_weight", "num_predict_frames": "num_predict_frames",
            "perceptual_weight": "perceptual_weight", "ssim_weight": "ssim_weight",
            "temporal_weight": "temporal_weight"}
    OVERRIDES = {"enabled": "enable_visual_dit", "geometry": "world_model_geometry",
                 "rgb_flow_weight": "rgb_flow_weight", "geometry_loss_weight": "geometry_loss_weight",
                 "depth_loss_weight": "depth_loss_weight", "normal_loss_weight": "normal_loss_weight",
                 "consistency_loss_weight": "consistency_loss_weight"}

    enabled: bool = True
    loss_weight: float | None = None       # None = HaloVLMConfig.visual_loss_weight (8.0)
    num_predict_frames: int = 5
    perceptual_weight: float = 0.1
    ssim_weight: float = 0.4
    temporal_weight: float = 0.0
    geometry: bool = False                 # also predict teacher depth and normals (RGB becomes auxiliary)
    rgb_flow_weight: float = 0.25
    geometry_loss_weight: float = 1.0
    depth_loss_weight: float = 1.0
    normal_loss_weight: float = 1.0
    consistency_loss_weight: float = 0.1
    dit: DiTConfig = Field(default_factory=DiTConfig)
