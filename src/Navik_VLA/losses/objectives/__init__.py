"""Loss objectives for HALE-WAM, registered in ``Navik_VLA.core.registry.LOSSES``."""

from Navik_VLA.core.registry import LOSSES
from Navik_VLA.losses.objectives.geometry_loss import GeometryLoss
from Navik_VLA.losses.objectives.motion_weighted_loss import MotionWeightedLoss
from Navik_VLA.losses.objectives.multi_scale_derivative_loss import MultiScaleDerivativeLoss
from Navik_VLA.losses.objectives.optical_flow_loss import OpticalFlowLoss
from Navik_VLA.losses.objectives.temporal_gradient_loss import TemporalGradientMatchingLoss
from Navik_VLA.losses.objectives.vita_loss import VitaLoss

for _name, _cls in (
    ("geometry_loss", GeometryLoss),
    ("motion_weighted_loss", MotionWeightedLoss),
    ("multi_scale_derivative_loss", MultiScaleDerivativeLoss),
    ("optical_flow_loss", OpticalFlowLoss),
    ("temporal_gradient_matching_loss", TemporalGradientMatchingLoss),
    ("vita_loss", VitaLoss),
):
    if _name not in LOSSES:
        LOSSES.add(_name, _cls)

__all__ = [
    "GeometryLoss",
    "MotionWeightedLoss",
    "MultiScaleDerivativeLoss",
    "OpticalFlowLoss",
    "TemporalGradientMatchingLoss",
    "VitaLoss",
]
