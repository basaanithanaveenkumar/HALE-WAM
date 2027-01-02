"""Map-style language dataset: every window is held in memory."""

from __future__ import annotations

from typing import Any

from loguru import logger
from torch.utils.data import Dataset

from Navik_VLA.core.exceptions import DatasetNotFoundError

from .language_dataset_config import LanguageDatasetConfig
from .language_sample_builder import LanguageSampleBuilder
from .language_window import LanguageWindow
from .language_window_generator import LanguageWindowGenerator


class LanguageDataset(Dataset):
    """A text dataset for stages without real images.

    Each item is a window of neighbouring chunks of one text (see :class:`LanguageWindow`):

    ``images``        [1, 3, H, W]  - one blank white picture (there is no real image)
    ``future_frames`` [p, 3, H, W]  - the next ``p`` chunks typed on white (MeanFlow target)
    ``input_ids`` / ``labels``      - context text, slots and the next chunks (next-token loss)

    There are no robot actions or states, so only the language and world-model losses train.
    Reads ``max_samples`` texts into memory; use the streaming dataset for more.

    Args:
        config: dataset settings.
        tokenizer: a ready tokenizer, or ``None`` to load ``config.tokenizer_name``.
    """

    def __init__(self, config: LanguageDatasetConfig | None = None, tokenizer=None, **kwargs) -> None:
        super().__init__()
        self.cfg = config or LanguageDatasetConfig(**kwargs)
        self.samples = LanguageSampleBuilder(self.cfg, tokenizer)
        self.tokenizer = self.samples.tokenizer  # the trainer reads this to decode text

        # Read the texts and cut every one of them into windows.
        generator = LanguageWindowGenerator(
            self.cfg.words_per_frame, self.cfg.num_context_chunks, self.cfg.num_predict_frames
        )
        texts = self._load_texts()
        self.windows: list[LanguageWindow] = [w for text in texts for w in generator.windows(text)]
        if not self.windows:
            raise DatasetNotFoundError(
                f"no text is long enough: a window needs "
                f"{self.cfg.num_context_chunks + self.cfg.num_predict_frames} chunks of "
                f"{self.cfg.words_per_frame} words"
            )
        logger.info(
            "LanguageDataset: {} texts  {} windows  {} words/frame  context={} chunks  dream=+{}",
            len(texts), len(self.windows), self.cfg.words_per_frame,
            self.cfg.num_context_chunks, self.cfg.num_predict_frames,
        )

    def _load_texts(self) -> list[str]:
        """Read ``max_samples`` texts of the configured Hugging Face dataset."""
        from datasets import load_dataset

        split = self.cfg.split
        if self.cfg.max_samples is not None:
            split = f"{split}[:{self.cfg.max_samples}]"  # only the first texts are read
        try:
            rows = load_dataset(self.cfg.dataset_name, split=split)
        except Exception as exc:
            raise DatasetNotFoundError(f"cannot load {self.cfg.dataset_name!r} ({split}): {exc}") from exc
        return [row[self.cfg.text_column] for row in rows]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples.build(self.windows[idx])
