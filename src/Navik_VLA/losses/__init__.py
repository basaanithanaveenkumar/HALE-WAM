"""HALE-WAM losses: objectives, regularizers, and composite terms."""

from Navik_VLA.core.registry import LOSSES
from Navik_VLA.losses.composite import F_func_temporal, make_dit_config
from Navik_VLA.losses.composite.navik_vlm_loss_node import NavikVlmLossNode
from Navik_VLA.losses.composite.weighted_sum_loss import WeightedSumLoss
from Navik_VLA.losses.objectives import (
    GeometryLoss,
    MotionWeightedLoss,
    MultiScaleDerivativeLoss,
    OpticalFlowLoss,
    TemporalGradientMatchingLoss,
    VitaLoss,
)
from Navik_VLA.losses.objectives.cross_entropy_loss_node import CrossEntropyLossNode
from Navik_VLA.losses.objectives.mse_loss_node import MseLossNode
from Navik_VLA.losses.regularizers import residual_penalty

for _name, _cls in (
    ("mse", MseLossNode),
    ("cross_entropy", CrossEntropyLossNode),
    ("weighted_sum", WeightedSumLoss),
    ("navik_vlm_loss", NavikVlmLossNode),
):
    if _name not in LOSSES:
        LOSSES.add(_name, _cls)

__all__ = [
    "CrossEntropyLossNode",
    "F_func_temporal",
    "GeometryLoss",
    "NavikVlmLossNode",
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
