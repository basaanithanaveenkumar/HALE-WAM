"""Data package: datasets, offline generation/caching, camera calibration, and action tokens.

Datasets and processors are registered via :func:`register_data_components` so importing
lightweight submodules (e.g. ``geometry_encoding``) never triggers optional simulator imports.
"""

from __future__ import annotations

from Navik_VLA.core.registry import DATASETS, GENERATORS, PROCESSORS


def register_data_components() -> None:
    """Register all HALE-WAM datasets, processors, and generators in the core registries."""
    from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer
    from Navik_VLA.data.datasets.action_state_normalizer import ActionStateNormalizer
    from Navik_VLA.data.datasets.airoa_moma_dataset.airoa_moma_dataset import AiroaMomaDataset
    from Navik_VLA.data.datasets.droid_dataset.droid_dataset import DROIDDataset
    from Navik_VLA.data.datasets.eo_dataset.eo_dataset import EODataset
    from Navik_VLA.data.datasets.hf_streaming.hf_streaming_dataset import StreamingRobotDataset
    from Navik_VLA.data.datasets.language_dataset.language_dataset import LanguageDataset
    from Navik_VLA.data.datasets.language_dataset.language_window_generator import (
        LanguageWindowGenerator,
    )
    from Navik_VLA.data.datasets.simulation_bc_dataset import SimulationBCDataset
    from Navik_VLA.data.generation.streaming_builder import RobotStreamingBuilder

    for name, cls in (
        ("eo", EODataset),
        ("droid", DROIDDataset),
        ("airoa_moma", AiroaMomaDataset),
        ("language", LanguageDataset),
        ("simulation_bc", SimulationBCDataset),
        ("hf_streaming", StreamingRobotDataset),
    ):
        if name not in DATASETS:
            DATASETS.add(name, cls)

    for name, cls in (
        ("action_state_normalizer", ActionStateNormalizer),
        ("action_tokenizer", ActionTokenizer),
    ):
        if name not in PROCESSORS:
            PROCESSORS.add(name, cls)

    for name, cls in (
        ("streaming_builder", RobotStreamingBuilder),
        ("language_window_generator", LanguageWindowGenerator),
    ):
        if name not in GENERATORS:
            GENERATORS.add(name, cls)


__all__ = ["register_data_components"]
