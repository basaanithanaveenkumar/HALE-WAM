"""Interleaved multi-dataset pretraining stream (egocentric + Airbot MMK2)."""

from __future__ import annotations

from collections.abc import Iterator
import math
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn


class PretrainMixDataset(IterableDataset):
    """Round-robin interleaves two streaming pretraining datasets with Option A ``action_dim_mask``.

    Any sample lacking ``action_dim_mask`` receives an all-ones mask over ``action_dim`` (or
    its native width before padding) so mixed batches (e.g. 20-D egocentric + 36-D Airbot MMK2)
    train the same ``FlowActionDecoder`` cleanly.
    """

    def __init__(
        self,
        datasets: list[IterableDataset],
        *,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.datasets = list(datasets)
        self.max_samples = max_samples

    @property
    def tokenizer(self) -> Any:
        return getattr(self.datasets[0], "tokenizer", None) if self.datasets else None

    def __len__(self) -> int:
        if self.max_samples is not None:
            return self.max_samples
        return sum(len(ds) for ds in self.datasets)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        info = get_worker_info()
        worker_cap = self.max_samples
        if self.max_samples is not None and info is not None and info.num_workers > 1:
            per_worker = math.ceil(self.max_samples / info.num_workers)
            remaining = self.max_samples - info.id * per_worker
            worker_cap = max(0, min(per_worker, remaining))
        iters = [iter(ds) for ds in self.datasets]
        yielded = 0
        while iters and (worker_cap is None or yielded < worker_cap):
            next_iters = []
            for it in iters:
                if worker_cap is not None and yielded >= worker_cap:
                    return
                try:
                    sample = next(it)
                except StopIteration:
                    continue
                if "action_dim_mask" not in sample and "actions" in sample:
                    sample = dict(sample)
                    sample["action_dim_mask"] = torch.ones(sample["actions"].size(-1), dtype=torch.float32)
                yield sample
                yielded += 1
                next_iters.append(it)
            iters = next_iters

    def sample_episode(self, max_frames: int = 120) -> dict[str, Any] | None:
        """Return a real episode from the first sub-dataset exposing ``sample_episode``."""
        for ds in self.datasets:
            fn = getattr(ds, "sample_episode", None)
            if fn is not None:
                ep = fn(max_frames=max_frames)
                if ep is not None:
                    return ep
        return None


def build_pretrain_mix_dataloader(
    datasets: list[IterableDataset],
    *,
    batch_size: int = 2,
    max_samples: int | None = None,
    num_workers: int = 0,
    pin_memory: bool = True,
    prefetch_factor: int = 4,
    persistent_workers: bool = True,
) -> DataLoader:
    """Build a ``DataLoader`` wrapping :class:`PretrainMixDataset`."""
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "collate_fn": eo_collate_fn,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
    return DataLoader(
        PretrainMixDataset(datasets, max_samples=max_samples),
        **kwargs,
    )
