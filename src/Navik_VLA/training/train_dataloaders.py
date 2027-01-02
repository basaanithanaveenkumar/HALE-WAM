"""Training dataloaders selectable by ``--dataset`` (EO-Data1.5M, DROID, AIRoA MoMa, language)."""

from __future__ import annotations

import argparse
from typing import Any

from hale_core.registry import NamedRegistry
from torch.utils.data import DataLoader

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.engine.local_dataloader_builder import LocalDataloaderBuilder
from Navik_VLA.training.engine.streaming_dataloader_builder import StreamingDataloaderBuilder

#: ``--dataset`` -> builder ``(args, img_size, tokenizer) -> DataLoader``.
TRAIN_DATALOADERS = NamedRegistry("training dataset")

TRAIN_DATALOADERS.register_module(name="eo")(LocalDataloaderBuilder.build_eo)
TRAIN_DATALOADERS.register_module(name="moma")(LocalDataloaderBuilder.build_moma)
TRAIN_DATALOADERS.register_module(name="language")(LocalDataloaderBuilder.build_language)
TRAIN_DATALOADERS.register_module(name="hf_stream")(StreamingDataloaderBuilder.build_hf_stream)
TRAIN_DATALOADERS.register_module(name="libero")(StreamingDataloaderBuilder.build_libero)
TRAIN_DATALOADERS.register_module(name="egocentric")(StreamingDataloaderBuilder.build_egocentric)
TRAIN_DATALOADERS.register_module(name="simulation_bc")(StreamingDataloaderBuilder.build_simulation_bc)
TRAIN_DATALOADERS.register_module(name="airbot_mmk2")(StreamingDataloaderBuilder.build_airbot_mmk2)
TRAIN_DATALOADERS.register_module(name="pretrain_mix")(StreamingDataloaderBuilder.build_pretrain_mix)


def _build_droid_loader(args: argparse.Namespace, img_size: int, tokenizer: Any) -> DataLoader:
    """DROID in LeRobot format from ``--droid_data_root``."""
    return LocalDataloaderBuilder.build_droid(args, img_size, tokenizer)


def consistency_data_ready(args: argparse.Namespace) -> bool:
    """True when ``--consistency_enabled`` and depth + kinematics exist for alignment."""
    return LocalDataloaderBuilder.consistency_data_ready(args)


def _geometry_targets(args: argparse.Namespace) -> list[str]:
    """The depth/normal targets of an enabled world model; empty for RGB only or no world model."""
    return LocalDataloaderBuilder.geometry_targets(args)


def _check_geometry_labels(args: argparse.Namespace) -> None:
    """Depth and normal targets need teacher, simulator, or offline DA3 cache geometry labels."""
    LocalDataloaderBuilder.check_geometry_labels(args)


def build_train_dataloader(args: argparse.Namespace, img_size: int, tokenizer: Any = None) -> DataLoader:
    """The training loader for ``args.dataset``.

    Raises:
        NavikVLAConfigError: for an unregistered dataset or a missing data root.
    """
    if args.dataset not in TRAIN_DATALOADERS:
        raise NavikVLAConfigError(f"unknown --dataset {args.dataset!r}; choose one of {list(TRAIN_DATALOADERS)}")
    LocalDataloaderBuilder.check_geometry_labels(args)
    return TRAIN_DATALOADERS.get(args.dataset)(args, img_size, tokenizer)
