"""HALE-WAM losses: objectives, regularizers, and composite terms."""

from Halo_VLA.core.registry import LOSSES
from Halo_VLA.losses.composite import F_func_temporal, make_dit_config
from Halo_VLA.losses.composite.halo_vlm_loss_node import HaloVlmLossNode
from Halo_VLA.losses.composite.weighted_sum_loss import WeightedSumLoss
from Halo_VLA.losses.objectives import (
    GeometryLoss,
    MotionWeightedLoss,
    MultiScaleDerivativeLoss,
    OpticalFlowLoss,
    TemporalGradientMatchingLoss,
    VitaLoss,
)
from Halo_VLA.losses.objectives.cross_entropy_loss_node import CrossEntropyLossNode
from Halo_VLA.losses.objectives.mse_loss_node import MseLossNode
from Halo_VLA.losses.regularizers import residual_penalty

for _name, _cls in (
    ("mse", MseLossNode),
    ("cross_entropy", CrossEntropyLossNode),
    ("weighted_sum", WeightedSumLoss),
    ("halo_vlm_loss", HaloVlmLossNode),
):
    if _name not in LOSSES:
        LOSSES.add(_name, _cls)

__all__ = [
    "CrossEntropyLossNode",
    "F_func_temporal",
    "GeometryLoss",
    "HaloVlmLossNode",
    "MotionWeightedLoss",
    "MseLossNode",
    "MultiScaleDerivativeLoss",
    "OpticalFlowLoss",
    "TemporalGradientMatchingLoss",
    "VitaLoss",
    "WeightedSumLoss",
    "make_dit_config",
    "residual_penalty",
]
