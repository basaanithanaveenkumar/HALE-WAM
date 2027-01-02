"""Helion-style training schedules subpackage re-exporting LR schedulers and registries."""

from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR

from Navik_VLA.core.registry import OPTIMIZERS, SCHEDULES
from Navik_VLA.training.optimizers import (
    MuonWithAuxAdamW,
    OptimizerFactory,
    register_hale_wam_optimizers,
    split_muon_parameters,
)

__all__ = [
    "ConstantLR",
    "CosineAnnealingLR",
    "MuonWithAuxAdamW",
    "OPTIMIZERS",
    "OptimizerFactory",
    "SCHEDULES",
    "register_hale_wam_optimizers",
    "split_muon_parameters",
]
