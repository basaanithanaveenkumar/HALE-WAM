"""The per-episode action arrays of a LeRobot (v2.x) dataset."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError


class LeRobotEpisodeReader:
    """Reads ``data/chunk-*/episode_*.parquet`` under ``data_root``.

    Args:
        data_root: the dataset folder (holds ``meta/`` and ``data/``).
        column: the action column.
    """

    def __init__(self, data_root: str | Path, column: str = "action") -> None:
        self.root, self.column = Path(data_root), column
        if not (self.root / "meta" / "info.json").is_file():
            raise DatasetNotFoundError(f"not a LeRobot dataset (no meta/info.json): {self.root}")
        self.paths = sorted((self.root / "data").glob("chunk-*/episode_*.parquet"))
        if not self.paths:
            raise DatasetNotFoundError(f"no episode parquet files under {self.root / 'data'}")

    def episodes(self) -> Iterator[tuple[Path, np.ndarray]]:
        """``(parquet path relative to the root, actions [T, D] float32)``, in file order."""
        for path in self.paths:
            column = pq.read_table(path, columns=[self.column]).column(self.column)
            actions = np.asarray(column.to_pylist(), np.float32)
            if actions.ndim != 2 or len(actions) == 0:
                logger.warning("skipping {}: actions have shape {}", path, actions.shape)
                continue
            yield path.relative_to(self.root), actions
