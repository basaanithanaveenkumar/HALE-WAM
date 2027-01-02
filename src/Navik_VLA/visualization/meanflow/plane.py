"""A square 2-D plotting area on a canvas."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas


class Plane:
    """Maps toy coordinates in ``[-LIMIT, LIMIT]`` to a square of the page.

    Args:
        canvas: where to draw.
        x, y: top-left corner.
        side: width and height.
    """

    LIMIT = 3.2

    def __init__(self, canvas: Canvas, x: float, y: float, side: float) -> None:
        self.canvas, self.x, self.y, self.side = canvas, x, y, side

    def at(self, point: np.ndarray) -> tuple[float, float]:
        """Page position of a toy point ``[2]``, kept inside the square."""
        share = np.clip((np.asarray(point) + self.LIMIT) / (2 * self.LIMIT), 0.01, 0.99)
        return self.x + self.side * float(share[0]), self.y + self.side * float(1 - share[1])

    def background(self, centres: np.ndarray) -> None:
        """The card with the target blobs marked."""
        self.canvas.card(self.x, self.y, self.side, self.side, radius=22)
        radius = self.side * 0.36 / (2 * self.LIMIT)
        for centre in centres:
            self.canvas.dot(*self.at(centre), radius, color.GREEN.pale)
