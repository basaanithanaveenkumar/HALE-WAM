"""Scene 1: one point, its curved path, the velocity at an instant and the average velocity."""

from __future__ import annotations

import torch

from Navik_VLA.visualization.meanflow.plane import Plane
from Navik_VLA.visualization.meanflow.toy_flows import ToyFlows
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.canvas import Canvas


class IdeaScene:
    """The path a flow takes for one point, with both kinds of velocity drawn on it.

    Args:
        flows: the trained toy models.
        steps: points along the finely integrated path.
    """

    def __init__(self, flows: ToyFlows, steps: int = 100) -> None:
        # Among many starting points, take the one whose path strays furthest from the straight
        # line between its ends.
        noise = torch.randn(4000, 2)
        paths = flows.walk_flow_matching(noise, steps)  # [steps + 1, 4000, 2]
        chord = paths[-1] - paths[0]  # [4000, 2]
        # Distance of every path point from the segment joining the ends.
        share = ((paths - paths[0]) * chord).sum(dim=2) / chord.pow(2).sum(dim=1).clamp(min=1e-6)  # [steps + 1, 4000]
        bend = (paths - (paths[0] + share.clamp(0, 1)[..., None] * chord)).norm(dim=2).amax(dim=0)  # [4000]
        bend[chord.norm(dim=1) < 0.8] = 0  # very short paths do not show much
        self.path = paths[:, int(bend.argmax())].numpy()  # [steps + 1, 2]
        self.flows = flows

    def frames(self):
        """``(canvas, milliseconds)`` of the scene."""
        steps = len(self.path) - 1
        for shown in range(0, steps + 1, 4):
            yield self._draw(shown, average=False), 110
        for _ in range(1):
            yield self._draw(steps, average=False), 1400
        yield self._draw(steps, average=True), 4200

    def _draw(self, shown: int, average: bool) -> Canvas:
        canvas = Canvas(1840, 1004)
        canvas.text(920, 52, "Two ways to describe the same journey from noise to data", 36, color.INK, bold=True,
                    anchor="mm")
        plane = Plane(canvas, 85, 106, 835)
        plane.background(self.flows.data.centres.numpy())
        points = [plane.at(p) for p in self.path]
        canvas.line(points, (214, 218, 232), 3)
        canvas.line(points[: shown + 1], color.VIDEO.strong, 7)
        canvas.dot(*points[0], 13, color.INK)
        canvas.text(points[0][0], points[0][1] + 20, "noise", 20, color.INK, bold=True, anchor="ma")
        steps = len(self.path) - 1
        here = points[shown]
        if not average:
            # The instantaneous velocity: the tangent where the point is now.
            index = min(shown, steps - 1)
            tangent = (self.path[index + 1] - self.path[index]) * steps  # data units per unit time
            tip = plane.at(self.path[shown] + 0.28 * tangent)
            canvas.arrow(here, tip, color.ACTION.strong, 6)
        else:
            canvas.arrow(points[0], points[-1], color.FUTURE.strong, 9)
        canvas.dot(*here, 11, color.VIDEO.strong)
        if shown == steps:
            canvas.text(points[-1][0], points[-1][1] - 22, "data", 20, color.INK, bold=True, anchor="md")

        x = 1010
        canvas.card(x, 180, 760, 300, radius=24, fill=color.ACTION.tint, outline=color.ACTION.strong,
                    line=4 if not average else 2)
        canvas.chip(x + 28, 206, "FLOW MATCHING", color.ACTION.strong, size=20)
        for row, words in enumerate(("learns the velocity at one instant,", "v(z, t): the orange arrow.",
                                     "The path bends, so sampling must take", "many small steps and keep asking.")):
            canvas.text(x + 32, 272 + 46 * row, words, 27, color.INK, bold=row == 1)
        canvas.card(x, 520, 760, 340, radius=24, fill=color.FUTURE.tint, outline=color.FUTURE.strong,
                    line=4 if average else 2)
        canvas.chip(x + 28, 546, "MEAN FLOW", color.FUTURE.strong, size=20)
        for row, words in enumerate(("learns the average velocity of an interval,", "u(z, r, t): the pink arrow.",
                                     "One arrow already points from the start", "of the interval to its end.")):
            canvas.text(x + 32, 612 + 46 * row, words, 27, color.INK, bold=row == 1)
        canvas.text(x + 32, 806, "z_t  =  z_r  +  (t - r) u(z_r, r, t)", 28, color.FUTURE.strong, bold=True)
        canvas.text(920, 975, "2-D toy: data is 8 blobs on a circle. Paths come from a model trained here.", 17,
                    color.SOFT, anchor="mm")
        return canvas
