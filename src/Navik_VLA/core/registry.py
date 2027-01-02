"""Central MMDetection-style component registries for HALE-WAM.

All 12 registries specified by CLAUDE.md Sections 4 and 9.2 live here so
layers, blocks, models, losses, metrics, datasets, loaders, processors,
generators, visualizers, optimizers, and schedules share one registry contract.
"""

from __future__ import annotations

from hale_core.exceptions import RegistryError
from hale_core.registry import NamedRegistry

LAYERS = NamedRegistry("layer", scope="Navik_VLA")
BLOCKS = NamedRegistry("block", scope="Navik_VLA")
MODELS = NamedRegistry("model", scope="Navik_VLA")
LOSSES = NamedRegistry("loss", scope="Navik_VLA")
METRICS = NamedRegistry("metric", scope="Navik_VLA")
DATASETS = NamedRegistry("dataset", scope="Navik_VLA")
LOADERS = NamedRegistry("loader", scope="Navik_VLA")
PROCESSORS = NamedRegistry("processor", scope="Navik_VLA")
GENERATORS = NamedRegistry("generator", scope="Navik_VLA")
VISUALIZERS = NamedRegistry("visualizer", scope="Navik_VLA")
OPTIMIZERS = NamedRegistry("optimizer", scope="Navik_VLA")
SCHEDULES = NamedRegistry("schedule", scope="Navik_VLA")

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
