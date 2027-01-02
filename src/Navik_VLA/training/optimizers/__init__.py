"""Training optimizer registry and factory (Muon default, AdamW, Adam, SGD)."""

import torch

from Navik_VLA.core.registry import OPTIMIZERS, SCHEDULES
from Navik_VLA.training.optimizers.muon_aux_adamw import (
    MuonWithAuxAdamW,
    split_muon_parameters,
)
from Navik_VLA.training.optimizers.optimizer_factory import (
    OptimizerFactory,
    register_hale_wam_optimizers,
)

for _name, _cls in (
    ("muon_aux_adamw", MuonWithAuxAdamW),
    ("adamw", torch.optim.AdamW),
):
    if _name not in OPTIMIZERS:
        OPTIMIZERS.add(_name, _cls)

for _name, _cls in (
    ("cosine", torch.optim.lr_scheduler.CosineAnnealingLR),
    ("constant", torch.optim.lr_scheduler.ConstantLR),
):
    if _name not in SCHEDULES:
        SCHEDULES.add(_name, _cls)

__all__ = [
    "MuonWithAuxAdamW",
    "OptimizerFactory",
    "register_hale_wam_optimizers",
    "split_muon_parameters",
]
