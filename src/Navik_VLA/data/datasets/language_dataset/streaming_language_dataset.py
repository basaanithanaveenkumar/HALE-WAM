"""Streaming language dataset: windows are cut while the texts arrive."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch.distributed as dist
from loguru import logger
from torch.utils.data import IterableDataset, get_worker_info

from Navik_VLA.core.exceptions import DatasetNotFoundError, NavikVLAConfigError

from .language_dataset_config import LanguageDatasetConfig
from .language_sample_builder import LanguageSampleBuilder
from .language_window_generator import LanguageWindowGenerator


class StreamingLanguageDataset(IterableDataset):
    """The same samples as :class:`LanguageDataset`, without loading the dataset first.

    Texts are streamed from the Hub, cut into windows on the fly and drawn only when yielded.
    ``config.max_samples`` is the number of windows in one epoch (required, because the
    trainer needs the epoch length for its learning-rate schedule). Every epoch restarts the
    stream, so it repeats the same first windows. A validation split needs a map-style dataset.

    Several processes (DDP ranks and loader workers) each take every n-th window, so none sees
    the same window twice.

    Args:
        config: dataset settings; ``max_samples`` must be set.
        tokenizer: a ready tokenizer, or ``None`` to load ``config.tokenizer_name``.
    """

    def __init__(self, config: LanguageDatasetConfig, tokenizer=None) -> None:
        super().__init__()
        if config.max_samples is None:
            raise NavikVLAConfigError("a streaming language dataset needs max_samples (windows per epoch)")
        self.cfg = config
        self.samples = LanguageSampleBuilder(config, tokenizer)
        self.tokenizer = self.samples.tokenizer
        self.generator = LanguageWindowGenerator(
            config.words_per_frame, config.num_context_chunks, config.num_predict_frames
        )

    @staticmethod
    def _rank_and_world() -> tuple[int, int]:
        """This process's place among all DDP ranks."""
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self) -> int:
        """Windows this rank yields per epoch (all loader workers together)."""
        return max(1, self.cfg.max_samples // self._rank_and_world()[1])

    def __iter__(self) -> Iterator[dict[str, Any]]:
        from datasets import load_dataset

        # 1. Which every-n-th window belongs to this rank and worker.
        rank, world = self._rank_and_world()
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        part, parts = rank * workers + worker, world * workers

        # 2. Open the stream.
        try:
            rows = load_dataset(self.cfg.dataset_name, split=self.cfg.split, streaming=True)
        except Exception as exc:
            raise DatasetNotFoundError(f"cannot stream {self.cfg.dataset_name!r}: {exc}") from exc
        logger.info("streaming {} (rank {}, worker {}): {} windows per epoch", self.cfg.dataset_name,
                    rank, worker, len(self))

        # 3. Cut windows, keep this part's, stop when the epoch is full.
        number = 0
        for row in rows:
            for window in self.generator.windows(row[self.cfg.text_column]):
                if number >= self.cfg.max_samples:
                    return
                if number % parts == part:
                    yield self.samples.build(window)
                number += 1
