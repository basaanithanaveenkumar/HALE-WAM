"""Interleaved multi-dataset pretraining stream (egocentric + Airbot MMK2)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset

from Halo_VLA.data.datasets.eo_dataset import eo_collate_fn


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
        iters = [iter(ds) for ds in self.datasets]
        yielded = 0
        while iters and (self.max_samples is None or yielded < self.max_samples):
            next_iters = []
            for it in iters:
                if self.max_samples is not None and yielded >= self.max_samples:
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

    def iter_dino_future_frames(self) -> Iterator[tuple[str, torch.Tensor]]:
        for ds in self.datasets:
            fn = getattr(ds, "iter_dino_future_frames", None)
            if fn is not None:
                yield from fn()

    def iter_depth_frames(self) -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
        for ds in self.datasets:
            fn = getattr(ds, "iter_depth_frames", None)
            if fn is not None:
                yield from fn()


def build_pretrain_mix_dataloader(
    datasets: list[IterableDataset],
    *,
    batch_size: int = 2,
    max_samples: int | None = None,
) -> DataLoader:
    """Build a ``DataLoader`` wrapping :class:`PretrainMixDataset`."""
    return DataLoader(
        PretrainMixDataset(datasets, max_samples=max_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=eo_collate_fn,
    )
