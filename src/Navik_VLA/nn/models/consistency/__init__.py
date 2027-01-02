"""Depth-action consistency: the depth the world model predicts and the motion the action head
predicts must describe the same movement (docs/depth_action_consistency.md)."""

from Navik_VLA.nn.models.consistency.depth_action_consistency import DepthActionConsistency
from Navik_VLA.nn.models.consistency.moving_camera_consistency import MovingCameraConsistency
from Navik_VLA.nn.models.consistency.multi_hypothesis_consistency import (
    MultiHypothesisDepthConsistency,
)
from Navik_VLA.nn.models.consistency.static_camera_consistency import StaticCameraConsistency

__all__ = [
    "DepthActionConsistency",
    "MovingCameraConsistency",
    "MultiHypothesisDepthConsistency",
    "StaticCameraConsistency",
]
