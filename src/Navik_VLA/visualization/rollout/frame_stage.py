"""A panel-sized video player: one frame at a time, with caption and progress."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font


class FrameStage:
    """Draws a sequence of frames one at a time in place, like a video player.

    Args:
        panel: the card to draw inside.
        signal: colours of the frame border, caption and progress bar.
        x, y: top-left corner relative to the panel.
        width, height: size of the frame; a non-square frame is centre-cropped, never stretched.
    """

    def __init__(
        self, panel: Panel, signal: color.Signal, *, x: int, y: int, width: int, height: int | None = None
    ) -> None:
        self.panel, self.signal = panel, signal
        self.x, self.y = x, y
        self.width, self.height = width, width if height is None else height

    def show(
        self,
        frame: np.ndarray | None,
        *,
        label: str = "",
        sublabel: str = "",
        progress: float = 0.0,
        empty: str = "no frames",
    ) -> None:
        """Draw ``frame`` as the current video frame, with labels and a progress bar below."""
        panel = self.panel
        if frame is None:
            panel.draw.rounded_rectangle(
                (
                    panel.left + self.x,
                    panel.top + self.y,
                    panel.left + self.x + self.width,
                    panel.top + self.y + self.height,
                ),
                14,
                color.CARD,
                self.signal.pale,
                2,
            )
            panel.draw.text(
                (panel.left + self.x + self.width // 2, panel.top + self.y + self.height // 2),
                empty,
                color.SOFT,
                get_font(15, bold=True),
                anchor="mm",
            )
        else:
            panel.image(
                _cover(frame, self.width, self.height),
                self.x,
                self.y,
                self.width,
                self.signal.strong,
                height=self.height,
            )
        y = self.y + self.height + 10
        if label:
            panel.text(self.x, y, label, 16, self.signal.strong, bold=True)
        if sublabel:
            panel.text(self.x, y + 22, sublabel, 13, color.HEADING)
        bar_y = self.y + self.height + 50
        panel.draw.rounded_rectangle(
            (
                panel.left + self.x,
                panel.top + bar_y,
                panel.left + self.x + self.width,
                panel.top + bar_y + 8,
            ),
            4,
            self.signal.pale,
        )
        filled = max(8, int(self.width * min(max(progress, 0.0), 1.0)))
        panel.draw.rounded_rectangle(
            (
                panel.left + self.x,
                panel.top + bar_y,
                panel.left + self.x + filled,
                panel.top + bar_y + 8,
            ),
            4,
            self.signal.strong,
        )


def _cover(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre-crop ``frame`` to the aspect ratio of ``width x height`` (no stretching)."""
    h, w = frame.shape[:2]
    target = width / height
    if w / h > target:
        new_w = max(1, round(h * target))
        start = (w - new_w) // 2
        return frame[:, start : start + new_w]
    new_h = max(1, round(w / target))
    start = (h - new_h) // 2
    return frame[start : start + new_h]
