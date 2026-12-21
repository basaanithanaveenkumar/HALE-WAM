"""Regularizer loss terms for HALE-WAM, registered in ``Halo_VLA.core.registry.LOSSES``."""

from Halo_VLA.core.registry import LOSSES
from Halo_VLA.losses.regularizers.residual_penalty import residual_penalty

if "residual_penalty" not in LOSSES:
    LOSSES.add("residual_penalty", residual_penalty)

__all__ = ["residual_penalty"]
