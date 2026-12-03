"""Load Halo-VLA training checkpoints, including those written before the package restructure."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from loguru import logger

import Halo_VLA.config
import Halo_VLA.config.model_config
from Halo_VLA.exceptions import CheckpointNotFoundError


class CheckpointLoader:
    """``torch.load`` that understands the pickled ``HaloVLMConfig`` of old and new checkpoints.

    A checkpoint stores the config object, and pickle records its module path. Checkpoints from
    before ``config`` moved inside the package name ``config.model_config``, so that name is
    mapped to the new module for the duration of the load only.
    """

    #: old module name -> module that now provides it.
    LEGACY_MODULES = {"config": Halo_VLA.config, "config.model_config": Halo_VLA.config.model_config}

    @classmethod
    def load(cls, path: str | Path, map_location: Any = "cpu", weights_only: bool = True) -> dict[str, Any]:
        """Read the checkpoint at ``path``.

        Args:
            path: checkpoint file.
            map_location: device the tensors are loaded to.
            weights_only: refuse arbitrary pickled objects; only ``HaloVLMConfig`` is allowed.
                Pass ``False`` only for checkpoints you trust.

        Raises:
            CheckpointNotFoundError: when ``path`` does not exist.
        """
        if not Path(path).is_file():
            raise CheckpointNotFoundError(f"Checkpoint not found: {path}")
        config_class = Halo_VLA.config.model_config.HaloVLMConfig
        allowed = [config_class, (config_class, "config.model_config.HaloVLMConfig")]
        with cls._legacy_modules(), torch.serialization.safe_globals(allowed):
            return torch.load(path, map_location=map_location, weights_only=weights_only)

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
