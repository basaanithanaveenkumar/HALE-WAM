"""Factory constructing geometry, motion, and optical-flow losses for RGBFramePredictor."""

from __future__ import annotations

from typing import Any

from Navik_VLA.losses.objectives.geometry_loss import GeometryLoss
from Navik_VLA.losses.objectives.motion_weighted_loss import MotionWeightedLoss
from Navik_VLA.losses.objectives.optical_flow_loss import OpticalFlowLoss


class RGBPredictorLossFactory:
    """Instantiates optional world-model auxiliary loss modules from config."""

    @staticmethod
    def build_geometry_loss(targets: Any, config: Any) -> GeometryLoss | None:
        """Construct ``GeometryLoss`` when depth or surface-normal targets are enabled."""
        if not targets.surface_geometry_channels:
            return None
        return GeometryLoss(
            depth_weight=getattr(config, "depth_loss_weight", 1.0),
            normal_weight=getattr(config, "normal_loss_weight", 1.0),
            consistency_weight=getattr(config, "consistency_loss_weight", 0.1),
            depth_multiscale_weight=getattr(config, "depth_multiscale_weight", 0.5),
            normal_multiscale_weight=getattr(config, "normal_multiscale_weight", 0.5),
            multiscale_levels=getattr(config, "multiscale_levels", 4),
            has_depth=targets.has_depth,
            has_normal=targets.has_normal,
        )

    @staticmethod
    def build_optical_flow_loss(targets: Any, config: Any) -> OpticalFlowLoss | None:
        """Construct ``OpticalFlowLoss`` when optical-flow targets are enabled."""
        if not targets.has_optical_flow:
            return None
        return OpticalFlowLoss(
            flow_weight=1.0,
            smoothness_weight=getattr(config, "optical_flow_smoothness_weight", 0.1),
        )

    @staticmethod
    def build_motion_loss(config: Any) -> MotionWeightedLoss | None:
        """Construct ``MotionWeightedLoss`` when motion weighting alpha > 0."""
        alpha = float(getattr(config, "world_model_motion_loss_alpha", 0.0))
        tau = float(getattr(config, "world_model_motion_loss_tau", 0.15))
        return MotionWeightedLoss(alpha=alpha, tau=tau) if alpha > 0.0 else None
