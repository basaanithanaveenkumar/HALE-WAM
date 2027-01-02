"""Scene 2: both models get the same noise and the same number of network evaluations."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.visualization.meanflow.plane import Plane
from Navik_VLA.visualization.meanflow.toy_flows import ToyFlows
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas


class RaceScene:
    """Particles walking from noise to data, flow matching on the left, MeanFlow on the right.

    Args:
        flows: the trained toy models.
        particles: points drawn per side.
        budgets: numbers of network evaluations to race with.
    """

    BLEND = 8

    def __init__(self, flows: ToyFlows, particles: int = 450, budgets: tuple[int, ...] = (1, 4, 32)) -> None:
        self.flows = flows
        noise = torch.randn(particles, 2)
        self.runs = []
        for steps in budgets:
            sides = (flows.walk_flow_matching(noise, steps), flows.walk_mean_flow(noise, steps))
            # The score uses many more points than are drawn.
            many = torch.randn(4000, 2)
            scores = (flows.data.on_target(flows.walk_flow_matching(many, steps)[-1]),
                      flows.data.on_target(flows.walk_mean_flow(many, steps)[-1]))
            self.runs.append((steps, [s.numpy() for s in sides], scores))
        # One colour per particle, by where it started, so it can be followed.
        angle = np.arctan2(noise[:, 1].numpy(), noise[:, 0].numpy())
        shades = color.ACTION_SHADES
        self.colors = [shades[int((a + np.pi) / (2 * np.pi) * len(shades)) % len(shades)] for a in angle]

    @property
    def scores(self) -> list[tuple[int, float, float]]:
        """``(steps, flow matching on target, MeanFlow on target)`` for every budget."""
        return [(steps, a, b) for steps, _, (a, b) in self.runs]

    def frames(self):
        """``(canvas, milliseconds)`` of the scene."""
        for steps, sides, scores in self.runs:
            blend = max(1, self.BLEND if steps <= 4 else 1)
            yield self._draw(steps, sides, scores, 0, 0.0, False), 800
            for k in range(steps):
                for part in range(1, blend + 1):
                    yield self._draw(steps, sides, scores, k, part / blend, False), 110 if steps <= 4 else 100
            yield self._draw(steps, sides, scores, steps - 1, 1.0, True), 2600

    def _draw(self, steps, sides, scores, k, share, done) -> Canvas:
        canvas = Canvas(1840, 1004)
        plural = "network call" if steps == 1 else "network calls"
        canvas.text(920, 52, f"Same noise, {steps} {plural} each", 38, color.INK, bold=True, anchor="mm")
        taken = k + (1 if share >= 1 else 0)
        for side, (name, signal, x) in enumerate((("FLOW MATCHING", color.ACTION, 110),
                                                    ("MEAN FLOW", color.FUTURE, 1010))):
            canvas.chip(x + 360, 100, name, signal.strong, size=22, centre=True)
            plane = Plane(canvas, x, 156, 720)
            plane.background(self.flows.data.centres.numpy())
            path = sides[side]  # [steps + 1, N, 2]
            now = path[k] * (1 - share) + path[k + 1] * share
            for index, tint in enumerate(self.colors):
                trail = [plane.at(p) for p in path[: k + 1, index]] + [plane.at(now[index])]
                canvas.line(trail[-2:], tuple((c + 3 * 255) // 4 for c in tint), 1.4)
                canvas.dot(*trail[-1], 4.2, tint)
            canvas.text(x, 898, f"step {taken} of {steps}", 22, color.HEADING, bold=True)
            if done:
                canvas.chip(x + 720 - 250, 890, f"{scores[side]:.0%} on target", signal.strong, size=20)
        canvas.text(920, 956, "green discs mark the data; a point is on target within 3 standard deviations of a blob",
                    17, color.SOFT, anchor="mm")
        return canvas
