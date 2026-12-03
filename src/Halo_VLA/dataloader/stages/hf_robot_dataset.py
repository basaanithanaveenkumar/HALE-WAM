"""A Hugging Face robot dataset that is only downloaded when first used."""

from __future__ import annotations

from typing import Any

import torch
from loguru import logger


class HFRobotDataset(torch.utils.data.Dataset):
    """Map-style view of a Hub dataset, loaded on first access.

    A dataset that fails to load is logged and treated as empty, so one unavailable source does
    not stop a mixture of many.

    Args:
        name: registry name, used in logs.
        spec: registry entry (needs ``hf_path``).
        cfg: stage config with ``split``, ``streaming`` and ``max_samples_per_dataset``.
        stage: training stage, used in logs.
        streaming_cap: samples taken from a stream when the config sets no maximum.
    """

    def __init__(self, *, name: str, spec: dict[str, Any], cfg: Any, stage: str, streaming_cap: int = 10_000) -> None:
        self.name = name
        self.spec = spec
        self.cfg = cfg
        self.stage = stage
        self.streaming_cap = streaming_cap
        self._data: list[dict] | None = None

    def _ensure_loaded(self) -> None:
        if self._data is not None:
            return
        logger.info("loading {} dataset {} from {}", self.stage, self.name, self.spec["hf_path"])
        try:
            from datasets import load_dataset

            ds = load_dataset(
                self.spec["hf_path"], split=self.cfg.split, streaming=self.cfg.streaming, trust_remote_code=True
            )
            cap = self.cfg.max_samples_per_dataset
            if self.cfg.streaming:
                self._data = list(ds.take(cap or self.streaming_cap))
            else:
                self._data = list(ds) if cap is None else list(ds.select(range(min(cap, len(ds)))))
        except Exception as exc:  # network, auth, missing split and schema errors all surface here
            logger.error("failed to load {}: {}", self.name, exc)
            self._data = []

    def __len__(self) -> int:
        self._ensure_loaded()
        return len(self._data)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._ensure_loaded()
        return self._data[idx]
