"""Cut texts into windows: the generator behind both the map-style and the streaming dataset."""

from __future__ import annotations

from collections.abc import Iterator

from .language_window import LanguageWindow
from .story_chunks import split_into_chunks


class LanguageWindowGenerator:
    """Yields :class:`LanguageWindow` objects from one text at a time.

    A window is ``num_context_chunks + num_dreamed_chunks`` neighbouring chunks. Windows move
    forward by ``num_dreamed_chunks``, so every chunk after the first context is dreamed once.

    Args:
        words_per_chunk: words in one chunk (and on one picture).
        num_context_chunks: chunks read as text.
        num_dreamed_chunks: chunks to dream.
    """

    def __init__(self, words_per_chunk: int, num_context_chunks: int, num_dreamed_chunks: int) -> None:
        self.words_per_chunk = words_per_chunk
        self.num_context_chunks = num_context_chunks
        self.num_dreamed_chunks = num_dreamed_chunks

    def windows(self, text: str) -> Iterator[LanguageWindow]:
        """The windows of ``text``; none if it is shorter than one window."""
        chunks = split_into_chunks(text, self.words_per_chunk)
        size = self.num_context_chunks + self.num_dreamed_chunks
        for first in range(0, len(chunks) - size + 1, self.num_dreamed_chunks):
            window = chunks[first : first + size]
            yield LanguageWindow(
                context=" ".join(window[: self.num_context_chunks]),
                dreamed_chunks=window[self.num_context_chunks :],
            )
