"""Regularizer loss terms for HALE-WAM, registered in ``Navik_VLA.core.registry.LOSSES``."""

from Navik_VLA.core.registry import LOSSES
from Navik_VLA.losses.regularizers.residual_penalty import residual_penalty

if "residual_penalty" not in LOSSES:
    LOSSES.add("residual_penalty", residual_penalty)

__all__ = ["residual_penalty"]
