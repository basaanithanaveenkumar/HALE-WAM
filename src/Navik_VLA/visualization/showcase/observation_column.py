"""The left column: what goes into the model."""

from __future__ import annotations

import textwrap

import numpy as np

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas
from Navik_VLA.visualization.showcase.frame_state import OBSERVE, FrameState
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


def heading(canvas: Canvas, x: float, y: float, title: str, signal: color.Signal, subtitle: str = "") -> None:
    """A section title as a chip in the section's colour, with a quiet line under it."""
    canvas.chip(x, y, title, signal.strong)
    if subtitle:
        canvas.text(x + 4, y + 44, subtitle, 17, color.HEADING)


class ObservationColumn:
    """Observed frames, the instruction and the robot state.

    Args:
        episode: the moments being animated.
    """

    X, WIDTH = 28, 506

    def __init__(self, episode: Episode) -> None:
        self.episode = episode
        states = np.stack([m.state for m in episode.moments])  # [M, S]
        # State dimensions that carry data.
        self.dimensions = np.flatnonzero(np.abs(states).max(axis=0) > 0)
        self.low, self.high = episode.state_low, episode.state_high
        self.largest = float(np.abs(states).max())

    def draw(self, canvas: Canvas, moment: ShowcasePrediction, state: FrameState) -> None:
        """Draw the column."""
        self._observations(canvas, moment, state)
        self._robot_state(canvas, moment, state)
        self._instruction(canvas, moment, state)

    def _observations(self, canvas, moment, state) -> None:
        x, width = self.X, self.WIDTH
        height = min(round(width / self.episode.aspect), 285)
        count = len(moment.context)
        timed = self.episode.history_seconds is not None
        subtitle = (f"{count} frames from the last {self.episode.history_seconds:.1f} s" if timed
                    else f"{count} past frames" if moment.future else f"{count} camera view{'s' if count != 1 else ''}")
        heading(canvas, x, 18, "OBSERVATION HISTORY" if timed else "OBSERVATION", color.VIDEO, subtitle)
        top = 106
        # Older frames peek out behind the current one.
        for offset in range(min(count - 1, 2), 0, -1):
            canvas.box(x - 7 * offset, top - 7 * offset, width, height, radius=18, fill=color.VIDEO.pale)
        if state.phase == OBSERVE:
            canvas.glow(x, top, width, height, color.VIDEO)
        canvas.picture(moment.context[state.observed], x, top, width, height, radius=16)
        canvas.chip(x + 12, top + 12, f"frame {state.observed + 1} of {count}", color.LABEL, size=15)
        # Progress through the observed frames.
        y = top + height + 26
        canvas.text(x, y, f"-{self.episode.history_seconds:.1f} s" if timed else "first", 16, color.SOFT, anchor="lm")
        canvas.text(x + width, y, "now" if timed else "last", 16, color.SOFT, anchor="rm")
        start, end = x + 72, x + width - 52
        canvas.box(start, y - 5, end - start, 10, radius=5, fill=color.VIDEO.pale)
        canvas.box(start, y - 5, max(10, (end - start) * (state.observed + 1) / count), 10, radius=5,
                   fill=color.VIDEO.strong)

    def _robot_state(self, canvas, moment, state) -> None:
        x, width = self.X, self.WIDTH
        heading(canvas, x, 446, "ROBOT STATE", color.STATE)
        canvas.text(x + 190, 464, f"{len(self.dimensions)} values at this moment", 16, color.HEADING, anchor="lm")
        if state.phase == OBSERVE:
            canvas.glow(x, 498, width, 152, color.STATE, radius=14)
        canvas.card(x, 498, width, 152, radius=14, fill=color.STATE.tint)
        base, tallest = 636, 122
        step = (width - 20) / max(len(self.dimensions), 1)
        for number, dimension in enumerate(self.dimensions):
            value = float(moment.state[dimension])
            if self.low is not None and self.high is not None:  # where the value sits in its range
                share = (value - float(self.low[dimension])) / max(float(self.high[dimension] - self.low[dimension]), 1e-6)
            else:
                share = abs(value) / max(self.largest, 1e-6)
            height = 8 + (tallest - 8) * min(max(share, 0.0), 1.0) * min(1.0, 0.3 + state.inputs)
            canvas.box(x + 12 + number * step, base - height, max(step - 6, 3), height, radius=4, fill=color.STATE.strong)

    def _instruction(self, canvas, moment, state) -> None:
        x, width = self.X, self.WIDTH
        heading(canvas, x, 690, "INSTRUCTION", color.TEXT)
        lines = textwrap.wrap(f"\u201c{moment.instruction}\u201d", 40)
        if len(lines) > 3:
            lines = [*lines[:2], lines[2][:38] + "\u2026"]
        if state.phase == OBSERVE:
            canvas.glow(x, 744, width, 124, color.TEXT, radius=56)
        canvas.card(x, 744, width, 124, radius=56, fill=color.TEXT.tint, outline=color.TEXT.strong)
        for number, line in enumerate(lines):
            canvas.text(x + width / 2, 806 + (number - (len(lines) - 1) / 2) * 28, line, 21, color.INK, bold=True,
                        anchor="mm")
