"""On-policy algorithms. Each lives in its own subpackage, which registers it in
:data:`~Halo_VLA.rl.mujoco.registry.ALGORITHMS` when imported; importing this package imports
them all, so a new algorithm needs no change here."""

import importlib
import pkgutil

from Halo_VLA.rl.mujoco.algorithms.algorithm_config import AlgorithmConfig
from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm

for _module in pkgutil.iter_modules(__path__):
    if _module.ispkg:
        importlib.import_module(f"{__name__}.{_module.name}")

__all__ = ["AlgorithmConfig", "OnPolicyAlgorithm"]
