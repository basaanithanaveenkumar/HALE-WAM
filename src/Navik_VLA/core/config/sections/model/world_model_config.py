"""``model.world_model``: single choice of future-frame predictor (``meanflow_dit`` or ``none``)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from Navik_VLA.core.config.sections.base import VLASection
from Navik_VLA.core.exceptions import NavikVLAConfigError

from .dit_config import DiTConfig

_TARGET_FIELDS: dict[str, set[str]] = {
    "rgb": {"ssim_weight", "temporal_weight", "rgb_flow_weight", "rgb_multiscale_weight", "motion_loss_alpha", "motion_loss_tau"},
    "depth": {"depth_loss_weight", "depth_multiscale_weight", "depth_temporal_weight", "num_depth_hypotheses"},
    "depth_residual": {"depth_residual_loss_weight", "depth_temporal_weight"},
    "normal": {"normal_loss_weight", "normal_multiscale_weight"},
    "optical_flow": {"optical_flow_loss_weight", "optical_flow_smoothness_weight"},
    "dino": {"dino_loss_weight"},
}


class WorldModelConfig(VLASection):
    """Future visual/geometric predictor (MeanFlow DiT, or ``none`` to disable)."""

    ARGS = {
        "loss_weight": "visual_loss_weight",
        "num_predict_frames": "num_predict_frames",
        "num_world_tokens_per_frame": "num_world_tokens_per_frame",
        "ssim_weight": "ssim_weight",
        "temporal_weight": "temporal_weight",
        "targets": "world_model_targets",
        "context_window": "world_model_context_window",
    }
    OVERRIDES = {
        "rgb_flow_weight": "rgb_flow_weight",
        "rgb_multiscale_weight": "rgb_multiscale_weight",
        "motion_loss_alpha": "world_model_motion_loss_alpha",
        "motion_loss_tau": "world_model_motion_loss_tau",
        "geometry_loss_weight": "geometry_loss_weight",
        "depth_loss_weight": "depth_loss_weight",
        "depth_residual_loss_weight": "depth_residual_loss_weight",
        "depth_temporal_weight": "depth_temporal_weight",
        "normal_loss_weight": "normal_loss_weight",
        "consistency_loss_weight": "consistency_loss_weight",
        "depth_multiscale_weight": "depth_multiscale_weight",
        "normal_multiscale_weight": "normal_multiscale_weight",
        "multiscale_levels": "multiscale_levels",
        "optical_flow_loss_weight": "optical_flow_loss_weight",
        "optical_flow_smoothness_weight": "optical_flow_smoothness_weight",
        "dino_loss_weight": "dino_loss_weight",
        "ego_motion_enabled": "ego_motion_enabled",
        "ego_motion_loss_weight": "ego_motion_loss_weight",
        "ego_motion_condition_dit": "ego_motion_condition_dit",
        "ego_motion_all_cameras": "ego_motion_all_cameras",
        "ego_motion_num_cameras": "ego_motion_num_cameras",
        "num_depth_hypotheses": "world_model_num_depth_hypotheses",
        "prior_bridge": "world_model_prior_bridge",
        "prior_std": "world_model_prior_std",
    }

    #: world model predictor: meanflow_dit (from-scratch MeanFlow DiT) | none
    choice: Literal["meanflow_dit", "none"] = "meanflow_dit"
    #: modalities predicted per future frame: subset of [rgb, depth, depth_residual, normal, optical_flow, dino]
    targets: list[Literal["rgb", "depth", "depth_residual", "normal", "optical_flow", "dino"]] = Field(
        default_factory=lambda: ["rgb"]
    )
    #: overall weight of the world-model loss (null = 8.0)
    loss_weight: float | None = Field(None, ge=0.0)
    #: number of future frames rolled out per context clip (None = derive from data.prediction_horizon_seconds * data.world_model_fps)
    num_predict_frames: int | None = Field(None, ge=1)
    #: number of <halo_world_video> query tokens per future frame
    num_world_tokens_per_frame: int = Field(1, ge=1)
    #: sliding window of history/generated frame embeddings passed to the world model
    context_window: int = Field(3, ge=1)
    #: RGB-only SSIM, temporal-consistency, and optical-flow losses
    ssim_weight: float = Field(0.4, ge=0.0)
    temporal_weight: float = Field(0.0, ge=0.0)
    rgb_flow_weight: float = Field(0.25, ge=0.0)
    rgb_multiscale_weight: float = Field(0.1, ge=0.0)
    motion_loss_alpha: float = Field(0.0, ge=0.0)
    motion_loss_tau: float = Field(0.15, gt=0.0)
    #: depth & surface-normal geometry losses (only when depth/normal in targets)
    geometry_loss_weight: float = Field(1.0, ge=0.0)
    depth_loss_weight: float = Field(1.0, ge=0.0)
    depth_residual_loss_weight: float = Field(1.0, ge=0.0)
    depth_temporal_weight: float = Field(0.0, ge=0.0)
    normal_loss_weight: float = Field(1.0, ge=0.0)
    consistency_loss_weight: float = Field(0.1, ge=0.0)
    depth_multiscale_weight: float = Field(0.5, ge=0.0)
    normal_multiscale_weight: float = Field(0.5, ge=0.0)
    multiscale_levels: int = Field(4, ge=1)
    #: parallel depth rollouts paired with parallel action trajectories (only when depth in targets)
    num_depth_hypotheses: int = Field(1, ge=1)
    #: optical-flow prediction weights (only when optical_flow in targets)
    optical_flow_loss_weight: float = Field(1.0, ge=0.0)
    optical_flow_smoothness_weight: float = Field(0.1, ge=0.0)
    #: DINOv2 patch-token flow-matching weight (only when dino in targets)
    dino_loss_weight: float = Field(1.0, ge=0.0)
    #: 6-DoF relative camera ego-motion SE(3) prediction head
    ego_motion_enabled: bool = False
    ego_motion_loss_weight: float = Field(0.5, ge=0.0)
    #: Inject predicted 6-DoF ego-motion embedding into DiT frame_conditions (zero-init residual)
    ego_motion_condition_dit: bool = False
    #: Predict 6-DoF ego-motion for all input camera variants via MultiCameraEgoMotionHead
    ego_motion_all_cameras: bool = False
    ego_motion_num_cameras: int = Field(3, ge=1)
    #: Gaussian-perturbed VLM spatial prior bridge matching
    prior_bridge: bool = True
    prior_std: float = Field(1.0, gt=0.0)
    #: MeanFlow DiT architecture and sampling hyperparameters
    dit: DiTConfig = Field(default_factory=DiTConfig)

    @model_validator(mode="after")
    def _validate_choice(self) -> WorldModelConfig:
        if self.choice == "none":
            self._require_allowed_fields("model.world_model", self.choice, set())
            return self
        if not self.targets:
            raise NavikVLAConfigError("model.world_model.targets must be non-empty when choice='meanflow_dit'")
        if self.dit.decoder_type in ("dino_latent_decoder", "dino_latent_flow") and "dino" not in self.targets:
            raise NavikVLAConfigError(
                f"model.world_model.dit.decoder_type={self.dit.decoder_type!r} requires 'dino' in model.world_model.targets"
            )

        allowed: set[str] = {
            "targets",
            "loss_weight",
            "num_predict_frames",
            "num_world_tokens_per_frame",
            "context_window",
            "ego_motion_enabled",
            "prior_bridge",
            "prior_std",
            "dit",
        }
        target_set = set(self.targets)
        for target, fields in _TARGET_FIELDS.items():
            if target in target_set:
                allowed |= fields
        if target_set & {"depth", "normal"}:
            allowed |= {"geometry_loss_weight", "consistency_loss_weight", "multiscale_levels"}
        if self.ego_motion_enabled:
            allowed |= {
                "ego_motion_loss_weight",
                "ego_motion_condition_dit",
                "ego_motion_all_cameras",
                "ego_motion_num_cameras",
            }
        self._require_allowed_fields("model.world_model", f"targets={self.targets}", allowed)
        return self

    def train_arguments(self) -> dict[str, Any]:
        out = super().train_arguments()
        if self.num_predict_frames is None:
            out.pop("num_predict_frames", None)
        return out

    def model_overrides(self) -> dict[str, Any]:
        out = super().model_overrides()
        if "choice" in self.model_fields_set:
            out["enable_visual_dit"] = self.choice == "meanflow_dit"
        return out
