"""Text as a "dream the next words" dataset for the world model.

Ordinary text goes in as tokens (normal language-model loss). With no real images, the
MeanFlow world model instead predicts the next chunks of the text as pictures: the words typed
in black on a white background (:class:`TextFrameRenderer`).
"""

from .language_dataset import LanguageDataset  # noqa: F401
from .language_dataset_config import LanguageDatasetConfig  # noqa: F401
from .language_io import build_language_dataloader  # noqa: F401
from .language_sample_builder import LanguageSampleBuilder  # noqa: F401
from .language_window import LanguageWindow  # noqa: F401
from .language_window_generator import LanguageWindowGenerator  # noqa: F401
from .story_chunks import split_into_chunks  # noqa: F401
from .streaming_language_dataset import StreamingLanguageDataset  # noqa: F401
from .text_frame_renderer import TextFrameRenderer  # noqa: F401

__all__ = [
    "LanguageDataset",
    "LanguageDatasetConfig",
    "LanguageSampleBuilder",
    "LanguageWindow",
    "LanguageWindowGenerator",
    "StreamingLanguageDataset",
    "TextFrameRenderer",
    "build_language_dataloader",
    "split_into_chunks",
]
