"""A text dataset the model dreams the continuation of (``dataset: language``)."""

from __future__ import annotations

from Navik_VLA.core.config.sections.base import VLASection


class LanguageConfig(VLASection):
    """Text dataset settings when ``data.dataset: language`` (TinyStories by default)."""

    ARGS = {
        "dataset_name": "language_dataset",
        "text_column": "language_text_column",
        "split": "language_split",
        "streaming": "language_streaming",
        "words_per_frame": "language_words_per_frame",
        "context_chunks": "language_context_chunks",
    }

    dataset_name: str = "roneneldan/TinyStories"   # any Hugging Face text dataset
    text_column: str = "text"
    split: str = "train"
    streaming: bool = False                # true: stream it; data.max_samples is then windows per epoch
    words_per_frame: int = 8               # words typed on one picture
    context_chunks: int = 8                # chunks read as text
