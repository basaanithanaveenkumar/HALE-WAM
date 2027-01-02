"""Load Navik-VLA training checkpoints, including those written before the package restructure."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from loguru import logger

import Navik_VLA.core.config
import Navik_VLA.core.config.model_config
from Navik_VLA.core.exceptions import CheckpointNotFoundError
from Navik_VLA.core.legacy_state_names import rename_legacy_keys


class CheckpointLoader:
    """``torch.load`` that understands the pickled ``NavikVLMConfig`` of old and new checkpoints.

    A checkpoint stores the config object, and pickle records its module path. Checkpoints from
    before ``config`` moved inside the package name ``config.model_config``, so that name is
    mapped to the new module for the duration of the load only.
    """

    #: old module name -> module that now provides it.
    LEGACY_MODULES = {
        "config": Navik_VLA.core.config,
        "config.model_config": Navik_VLA.core.config.model_config,
        "Navik_VLA.config": Navik_VLA.core.config,
        "Navik_VLA.config.model_config": Navik_VLA.core.config.model_config,
    }

    @classmethod
    def load(cls, path: str | Path, map_location: Any = "cpu", weights_only: bool = True) -> dict[str, Any]:
        """Read the checkpoint at ``path``.

        Args:
            path: checkpoint file.
            map_location: device the tensors are loaded to.
            weights_only: refuse arbitrary pickled objects; only ``NavikVLMConfig`` is allowed.
                Pass ``False`` only for checkpoints you trust.

        Raises:
            CheckpointNotFoundError: when ``path`` does not exist.
        """
        if not Path(path).is_file():
            raise CheckpointNotFoundError(f"Checkpoint not found: {path}")
        config_class = Navik_VLA.core.config.model_config.NavikVLMConfig
        allowed = [
            config_class,
            (config_class, "config.model_config.NavikVLMConfig"),
            (config_class, "Navik_VLA.config.model_config.NavikVLMConfig"),
        ]
        with cls._legacy_modules(), torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(path, map_location=map_location, weights_only=weights_only)
        cls._restore_old_defaults(checkpoint)
        return checkpoint

    @staticmethod
    def _restore_old_defaults(checkpoint: Any) -> None:
        """Read old module names, and give configs saved before a field existed the value they were trained with."""
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint["model_state_dict"] = rename_legacy_keys(checkpoint["model_state_dict"])
        config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
        # Unpickling skips __init__, so a missing field would silently read today's default.
        if config is not None and "pos_encoding" not in vars(config):
            config.pos_encoding = "learned"
            logger.info("checkpoint predates RoPE: using pos_encoding=learned")
        if config is not None and "flow_prediction" not in vars(config):
            config.flow_prediction = "velocity"
            logger.info("checkpoint's action head outputs the velocity: using flow_prediction=velocity")

    @classmethod
    @contextmanager
    def _legacy_modules(cls) -> Iterator[None]:
        """Temporarily provide the old module names, without replacing modules already imported."""
        added = [name for name in cls.LEGACY_MODULES if name not in sys.modules]
        for name in added:
            sys.modules[name] = cls.LEGACY_MODULES[name]
        logger.debug("legacy checkpoint module aliases active: {}", added)
        try:
            yield
        finally:
            for name in added:
                sys.modules.pop(name, None)
