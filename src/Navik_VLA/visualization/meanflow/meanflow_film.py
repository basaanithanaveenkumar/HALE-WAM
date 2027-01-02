"""The whole MeanFlow explanation, scene after scene."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image


class MeanFlowFilm:
    """Plays scenes in order.

    Args:
        scenes: objects with ``frames()`` yielding ``(canvas, milliseconds)``.
        pace: multiplies every duration; above 1 is slower.
    """

    def __init__(self, scenes: list, pace: float = 1.0) -> None:
        self.scenes = scenes
        self.pace = pace

    def frames(self) -> Iterator[tuple[Image.Image, int]]:
        """``(picture, milliseconds)`` for the whole film."""
        for scene in self.scenes:
            for canvas, milliseconds in scene.frames():
                yield canvas.image(), int(milliseconds * self.pace)
