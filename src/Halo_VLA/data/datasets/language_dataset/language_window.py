"""One window of a text: what the model reads and what it must dream."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageWindow:
    """Consecutive chunks of one text.

    Attributes:
        context: the words the model reads as ordinary text.
        dreamed_chunks: the next chunks, one per predicted frame. They are the target of the
            language loss (joined) and of the world model (each one drawn as a picture).
    """

    context: str
    dreamed_chunks: list[str]
