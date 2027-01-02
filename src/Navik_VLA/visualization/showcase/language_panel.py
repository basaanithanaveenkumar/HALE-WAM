"""The predicted text: the reply the language head writes."""

from __future__ import annotations

import textwrap

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.frame_state import WRITE, FrameState
from Navik_VLA.visualization.showcase.observation_column import heading
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


class LanguagePanel:
    """A card in the right column, between the predicted frames and the action chunk.

    In the replies ``[N future frames]`` and ``[action]`` stand for the query tokens, which are
    part of the text the model writes.
    """

    X, WIDTH = 1306, 506
    TOP, HEIGHT = 498, 156
    LINE, LINES = 40, 3  # characters per line, lines that fit

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the panel with the words written so far."""
        x, top, width = self.X, self.TOP, self.WIDTH
        heading(canvas, x, 446, "PREDICTED TEXT", color.TEXT)
        if state.phase == WRITE:
            canvas.glow(x, top, width, self.HEIGHT, color.TEXT, radius=16)
        canvas.card(x, top, width, self.HEIGHT, radius=16, fill=color.TEXT.tint, outline=color.TEXT.pale)
        canvas.text(x + 18, top + 14, "HALE-WAM writes", 15, color.TEXT.strong, bold=True)

        words = moment.predicted_answer.split()
        written = " ".join(words[: state.words])
        if state.phase == WRITE and state.words < len(words):
            written += " \u258c"  # the cursor while writing
        if not written:
            canvas.text(x + 18, top + 52, "not written yet", 20, color.SOFT)
        lines = textwrap.wrap(written, self.LINE)
        if len(lines) > self.LINES:
            lines = [*lines[: self.LINES - 1], lines[self.LINES - 1][:-1] + "\u2026"]
        for number, line in enumerate(lines):
            canvas.text(x + 18, top + 48 + number * 32, line, 21, color.INK, bold=True)
