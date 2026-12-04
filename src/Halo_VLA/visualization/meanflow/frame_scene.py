"""Scene 4: the sampler of a HALE-WAM checkpoint painting its frames."""

from __future__ import annotations

import numpy as np

from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.canvas import Canvas


class FrameScene:
    """Noise becoming pictures, from saved sampling paths.

    Args:
        paths: ``[F, N + 1, H, W, 3]`` uint8, per frame the picture after 0 .. N steps.
        recorded: ``[F, H, W, 3]`` uint8, the images the model was trained to produce.
        note: where the paths come from; shown on every frame.
    """

    BLEND = 8

    def __init__(self, paths: np.ndarray, recorded: np.ndarray, note: str) -> None:
        self.paths, self.recorded, self.note = paths, recorded, note

    def frames(self):
        """``(canvas, milliseconds)`` of the scene."""
        steps = self.paths.shape[1] - 1
        yield self._draw(0, 0.0, False), 1200
        for k in range(steps):
            for part in range(1, self.BLEND + 1):
                yield self._draw(k, part / self.BLEND, False), 130
            yield self._draw(k, 1.0, False), 500
        yield self._draw(steps - 1, 1.0, True), 4500

    def _draw(self, k: int, share: float, compare: bool) -> Canvas:
        canvas = Canvas(1840, 1004)
        steps = self.paths.shape[1] - 1
        canvas.text(920, 54, f"The same sampler inside HALE-WAM: pictures in {steps} steps", 38, color.INK, bold=True,
                    anchor="mm")
        count, side = len(self.paths), 450
        gap = (1840 - count * side) / (count + 1)
        for index in range(count):
            x = gap + index * (side + gap)
            # MeanFlow moves in a straight line within a step, so the blend is exact.
            picture = (self.paths[index, k] * (1 - share) + self.paths[index, k + 1] * share).astype(np.uint8)
            canvas.chip(x + side / 2, 106, f"image {index + 1}", color.FUTURE.strong, size=18, centre=True)
            canvas.card(x - 6, 156, side + 12, side + 12, radius=20, outline=color.FUTURE.strong, line=3)
            canvas.picture(picture, x, 162, side, side, radius=16)
            if compare:
                canvas.chip(x + side / 2, 626, "training target", color.GREEN.strong, size=15, centre=True)
                canvas.card(x + 100, 668, 256, 256, radius=16, outline=color.GREEN.strong, line=3)
                canvas.picture(self.recorded[index], x + 103, 671, 250, 250, radius=13)
        position = k + share
        canvas.box(420, 940, 1000, 14, radius=7, fill=color.FUTURE.pale)
        canvas.box(420, 940, max(14, 1000 * position / steps), 14, radius=7, fill=color.FUTURE.strong)
        canvas.text(398, 947, "noise", 18, color.HEADING, bold=True, anchor="rm")
        canvas.text(1442, 947, "image", 18, color.HEADING, bold=True, anchor="lm")
        canvas.text(920, 982, self.note, 16, color.SOFT, anchor="mm")
        return canvas
