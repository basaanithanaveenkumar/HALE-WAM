"""Builder of the language training loader."""

from __future__ import annotations

from torch.utils.data import DataLoader

from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn

from .language_dataset import LanguageDataset
from .language_dataset_config import LanguageDatasetConfig
from .streaming_language_dataset import StreamingLanguageDataset


def build_language_dataloader(
    batch_size: int = 4,
    num_workers: int = 0,
    tokenizer=None,
    split: str = "train",
    shuffle: bool = True,
    pin_memory: bool = True,
    **config_fields,
) -> DataLoader:
    """Build a DataLoader of language windows, compatible with ``hale-wam-train``.

    The batch keys match the EO, MoMa and DROID loaders, so the training loop needs no change.

    Args:
        batch_size: samples per batch.
        num_workers: loader processes (drawing the pictures is the main cost).
        tokenizer: the LLM's tokenizer, or ``None`` for the cosmo2 default.
        split: ``"train"`` or ``"validation"``.
        shuffle: shuffle a map-style training split every epoch (a stream keeps its order).
        pin_memory: pin batches when workers are used.
        **config_fields: any :class:`LanguageDatasetConfig` field (``streaming``, ``words_per_frame``, ...).
    """
    config = LanguageDatasetConfig(split=split, **config_fields)
    if config.streaming:
        dataset = StreamingLanguageDataset(config, tokenizer)
        shuffle = False  # a stream cannot be shuffled by the loader
    else:
        dataset = LanguageDataset(config, tokenizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and split == "train",
        num_workers=num_workers,
        collate_fn=eo_collate_fn,
        pin_memory=pin_memory and num_workers > 0,
        drop_last=len(dataset) > batch_size,
    )
