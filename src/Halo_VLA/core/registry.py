"""Central MMDetection-style component registries for HALE-WAM.

All 12 registries specified by CLAUDE.md Sections 4 and 9.2 live here so
layers, blocks, models, losses, metrics, datasets, loaders, processors,
generators, visualizers, optimizers, and schedules share one registry contract.
"""

from __future__ import annotations

from hale_core.exceptions import RegistryError
from hale_core.registry import NamedRegistry

LAYERS = NamedRegistry("layer", scope="Halo_VLA")
BLOCKS = NamedRegistry("block", scope="Halo_VLA")
MODELS = NamedRegistry("model", scope="Halo_VLA")
LOSSES = NamedRegistry("loss", scope="Halo_VLA")
METRICS = NamedRegistry("metric", scope="Halo_VLA")
DATASETS = NamedRegistry("dataset", scope="Halo_VLA")
LOADERS = NamedRegistry("loader", scope="Halo_VLA")
PROCESSORS = NamedRegistry("processor", scope="Halo_VLA")
GENERATORS = NamedRegistry("generator", scope="Halo_VLA")
VISUALIZERS = NamedRegistry("visualizer", scope="Halo_VLA")
OPTIMIZERS = NamedRegistry("optimizer", scope="Halo_VLA")
SCHEDULES = NamedRegistry("schedule", scope="Halo_VLA")

ALL_REGISTRIES: dict[str, NamedRegistry] = {
    "layers": LAYERS,
    "blocks": BLOCKS,
    "models": MODELS,
    "losses": LOSSES,
    "metrics": METRICS,
    "datasets": DATASETS,
    "loaders": LOADERS,
    "processors": PROCESSORS,
    "generators": GENERATORS,
    "visualizers": VISUALIZERS,
    "optimizers": OPTIMIZERS,
    "schedules": SCHEDULES,
}

__all__ = [
    "ALL_REGISTRIES",
    "BLOCKS",
    "DATASETS",
    "GENERATORS",
    "LAYERS",
    "LOADERS",
    "LOSSES",
    "METRICS",
    "MODELS",
    "OPTIMIZERS",
    "PROCESSORS",
    "NamedRegistry",
    "RegistryError",
    "SCHEDULES",
    "VISUALIZERS",
]
