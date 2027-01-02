"""Scene 4: the sampler of a HALE-WAM checkpoint painting its frames."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas


class FrameScene:
    """Noise becoming pictures, from saved sampling paths.

    Frames are played one at a time like a video, never tiled side by side.

    Args:
        paths: ``[F, N + 1, H, W, 3]`` uint8, per frame the picture after 0 .. N steps.
        recorded: ``[F, H, W, 3]`` uint8, the images the model was trained to produce.
        note: where the paths come from; shown on every frame.
    """

    BLEND = 4

    def __init__(self, paths: np.ndarray, recorded: np.ndarray, note: str) -> None:
        self.paths, self.recorded, self.note = paths, recorded, note

    def frames(self):
        """``(canvas, milliseconds)`` of the scene, playing each frame in place."""
        steps = self.paths.shape[1] - 1
        count = len(self.paths)
        for index in range(count):
            for k in range(steps):
                for part in range(1, self.BLEND + 1):
                    yield self._draw(index, k, part / self.BLEND, False), 90
                yield self._draw(index, k, 1.0, False), 280
            yield self._draw(index, steps - 1, 1.0, True), 950

    def _draw(self, index: int, k: int, share: float, compare: bool) -> Canvas:
        canvas = Canvas(1840, 1004)
        steps = self.paths.shape[1] - 1
        count = len(self.paths)
        canvas.text(920, 54, f"The same sampler inside HALE-WAM: pictures in {steps} steps", 38, color.INK, bold=True,
                    anchor="mm")

        # MeanFlow moves in a straight line within a step, so the blend is exact.
        picture = (self.paths[index, k] * (1 - share) + self.paths[index, k + 1] * share).astype(np.uint8)
        if compare:
            side = 400
            for x, image, label, tint in (
                (400, picture, "generated", color.FUTURE.strong),
                (1040, self.recorded[index], "training target", color.GREEN.strong),
            ):
                canvas.chip(x + side / 2, 112, label, tint, size=18, centre=True)
                canvas.card(x - 6, 166, side + 12, side + 12, radius=20, outline=tint, line=3)
                canvas.picture(image, x, 172, side, side, radius=16)
        else:
            side = 500
            x = (1840 - side) / 2
            canvas.chip(x + side / 2, 112, f"frame {index + 1} of {count}", color.FUTURE.strong, size=20, centre=True)
            canvas.card(x - 6, 176, side + 12, side + 12, radius=20, outline=color.FUTURE.strong, line=3)
            canvas.picture(picture, x, 182, side, side, radius=16)

        # Progress through the sampled frames, and within one frame through the sampler steps.
        horizon = (index + (1.0 if compare else k + share) / max(steps, 1)) / max(count, 1)
        canvas.box(420, 760, 1000, 12, radius=6, fill=color.VIDEO.pale)
        canvas.box(420, 760, max(12, 1000 * horizon), 12, radius=6, fill=color.VIDEO.strong)
        canvas.text(398, 766, "now", 17, color.HEADING, bold=True, anchor="rm")
        canvas.text(1442, 766, f"{count} frames ahead", 17, color.HEADING, bold=True, anchor="lm")

        position = k + share
        canvas.box(420, 900, 1000, 14, radius=7, fill=color.FUTURE.pale)
        canvas.box(420, 900, max(14, 1000 * position / max(steps, 1)), 14, radius=7, fill=color.FUTURE.strong)
        canvas.text(398, 907, "noise", 18, color.HEADING, bold=True, anchor="rm")
        canvas.text(1442, 907, "image", 18, color.HEADING, bold=True, anchor="lm")
        canvas.text(920, 966, self.note, 16, color.SOFT, anchor="mm")
        return canvas
