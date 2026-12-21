"""Language + world-model dreamed continuation output."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class Dream:
    """What the model dreamed for one text.

    Attributes:
        text: the dreamed continuation, as words.
        frames: the dreamed pictures of the next chunks, in order (text typed on white).
    """

    text: str
    frames: list[Image.Image]
