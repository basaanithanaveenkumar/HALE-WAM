"""Cut a story into fixed-size word chunks."""

from __future__ import annotations


def split_into_chunks(story: str, words_per_chunk: int) -> list[str]:
    """Split ``story`` into chunks of exactly ``words_per_chunk`` words.

    The incomplete chunk at the end is dropped, so every picture holds the same amount of text.

    Args:
        story: the full story text.
        words_per_chunk: how many words go into one chunk.

    Returns:
        The chunks, each one a single space-separated string. Empty for a very short story.
    """
    words = story.split()
    full_chunks = len(words) // words_per_chunk
    return [" ".join(words[i * words_per_chunk : (i + 1) * words_per_chunk]) for i in range(full_chunks)]
