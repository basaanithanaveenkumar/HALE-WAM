"""Training optimizer registry and factory (Muon default, AdamW, Adam, SGD)."""

from Halo_VLA.training.optimizers.muon_aux_adamw import (
    MuonWithAuxAdamW,
    split_muon_parameters,
)
from Halo_VLA.training.optimizers.optimizer_factory import (
    OptimizerFactory,
    register_hale_wam_optimizers,
)

__all__ = [
    "MuonWithAuxAdamW",
    "OptimizerFactory",
    "register_hale_wam_optimizers",
    "split_muon_parameters",
]
