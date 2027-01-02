"""Settings of the language "dream" dataset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LanguageDatasetConfig:
    """Hyper-parameters for text -> Navik-VLA batches.

    A text is cut into *chunks* of ``words_per_frame`` words. One training item holds
    ``num_context_chunks`` chunks as ordinary text and the next ``num_predict_frames`` chunks as
    the thing to dream: as text (language loss) and as pictures of that text typed on a white
    background (MeanFlow world-model loss).
    """

    dataset_name: str = "roneneldan/TinyStories"  # any Hugging Face text dataset
    text_column: str = "text"
    split: str = "train"                          # "train" or "validation"
    streaming: bool = False                       # read the dataset as a stream instead of loading it

    tokenizer_name: str = "HuggingFaceTB/cosmo2-tokenizer"
    img_size: int = 224
    img_mean: tuple[float, ...] = (0.485, 0.456, 0.406)  # same normalisation as every other dataset
    img_std: tuple[float, ...] = (0.229, 0.224, 0.225)

    words_per_frame: int = 8      # words typed on one picture
    num_context_chunks: int = 8   # chunks given to the model as text
    num_predict_frames: int = 5   # chunks to dream (the DiT needs at least 5)
    font_size: int = 28           # pixels, at img_size 224
    margin: int = 12              # empty border around the text, in pixels

    max_seq_len: int = 512
    max_samples: int | None = None  # stories to read (windows to yield when streaming); None = all
