"""Locally collected episodes (preference / DAgger / hindsight data)."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from loguru import logger


class LocalRobotDataset(torch.utils.data.Dataset):
    """Minimal stub for locally-collected preference / DAgger / hindsight datasets.

    Reads LeRobot-format episode files from *data_root*.  Falls back to an
    empty dataset if the directory does not exist yet (robot not yet deployed).
    """

    def __init__(self, *, name: str, spec: dict[str, Any], data_root: str) -> None:
        self.name = name
        self.spec = spec
        self.data_root = data_root
        self._data: list[dict] | None = None

    def _ensure_loaded(self) -> None:
        if self._data is not None:
            return
        logger.info("loading local dataset {} from {}", self.name, self.data_root)
        if not os.path.isdir(self.data_root):
            logger.warning(
                "local dataset {} root {} does not exist — empty dataset",
                self.name,
                self.data_root,
            )
            self._data = []
            return
        try:
            episodes = []
            for fname in sorted(os.listdir(self.data_root)):
                if fname.endswith(".json"):
                    with open(os.path.join(self.data_root, fname)) as fh:
                        episodes.append(json.load(fh))
            self._data = episodes
        except Exception as exc:
            logger.error("failed to load local dataset {} — {}", self.name, exc)
            self._data = []

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._data)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._ensure_loaded()
        return self._data[idx]  # type: ignore[index]
