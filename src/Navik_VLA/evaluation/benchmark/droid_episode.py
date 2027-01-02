"""Every moment of the DROID data a run was trained on, in a fixed order."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch

from Navik_VLA.core.exceptions import DatasetNotFoundError
from Navik_VLA.training.train_arg_parser import parse_args
from Navik_VLA.training.train_dataloaders import build_train_dataloader


class DroidEpisode:
    """The dataset exactly as the training run built it, read in order instead of shuffled.

    Args:
        run_config: the training run's YAML.
        data_root: folder of the LeRobot data (replaces the config's relative path).
        image_size: the model's image side.

    Raises:
        DatasetNotFoundError: when the folder is missing or holds no sample.
    """

    def __init__(self, run_config: str, data_root: str, image_size: int) -> None:
        if not Path(data_root).is_dir():
            raise DatasetNotFoundError(f"DROID data not found: {data_root}")
        self.args = parse_args(["--config", run_config, "--droid_data_root", data_root])
        loader = build_train_dataloader(self.args, image_size, None)
        self.dataset, self.collate = loader.dataset, loader.collate_fn
        if len(self.dataset) == 0:
            raise DatasetNotFoundError(f"no DROID sample under {data_root}")
        self.tokenizer = self.dataset.tokenizer
        self._samples: list | None = None

    def __len__(self) -> int:
        return len(self.dataset)

    def batch(self, indices: list[int], device: torch.device) -> dict:
        """The collated samples ``indices``, tensors on ``device``."""
        if self._samples is None:  # decoding video is slow and the episode is small: read it once
            self._samples = [self.dataset[i] for i in range(len(self.dataset))]
        batch = self.collate([self._samples[i] for i in indices])
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}

    def batches(self, size: int, device: torch.device) -> Iterator[dict]:
        """The whole episode in order, ``size`` samples at a time."""
        for start in range(0, len(self), size):
            yield self.batch(list(range(start, min(start + size, len(self)))), device)
