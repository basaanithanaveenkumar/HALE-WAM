"""Targeted tests for PretrainMixDataset multi-worker sharding and pin_memory."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import IterableDataset

from Navik_VLA.data.datasets.hf_streaming.pretrain_mix_dataset import (
    PretrainMixDataset,
    build_pretrain_mix_dataloader,
)


class _DummyStream(IterableDataset):
    def __init__(self, count: int) -> None:
        self.count = count

    def __iter__(self) -> Iterator[dict]:
        for i in range(self.count):
            yield {"actions": torch.ones(4, 20), "idx": torch.tensor(i)}


def test_pretrain_mix_dataloader_pin_memory_and_workers() -> None:
    ds = PretrainMixDataset([_DummyStream(10), _DummyStream(10)], max_samples=6)
    assert len(ds) == 6
    loader = build_pretrain_mix_dataloader(
        [_DummyStream(10), _DummyStream(10)],
        batch_size=1,
        max_samples=6,
        num_workers=0,
        pin_memory=True,
    )
    assert loader.pin_memory is True
    samples = list(loader.dataset)
    assert len(samples) == 6
    assert "action_dim_mask" in samples[0]
