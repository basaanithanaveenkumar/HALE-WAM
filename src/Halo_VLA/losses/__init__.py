"""HALE-WAM losses: objectives, regularizers, and composite terms."""

from Halo_VLA.losses.composite import F_func_temporal, make_dit_config
from Halo_VLA.losses.objectives import (
    GeometryLoss,
    MotionWeightedLoss,
    MultiScaleDerivativeLoss,
    OpticalFlowLoss,
    TemporalGradientMatchingLoss,
    VitaLoss,
)
from Halo_VLA.losses.regularizers import residual_penalty

__all__ = [
    "F_func_temporal",
    "GeometryLoss",
    "MotionWeightedLoss",
    "MultiScaleDerivativeLoss",
    "OpticalFlowLoss",
    "TemporalGradientMatchingLoss",
    "VitaLoss",
    "make_dit_config",
    "residual_penalty",
]
