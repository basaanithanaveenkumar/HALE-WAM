"""Scores teachers on simulator frames: average error and edge sharpness (boundary F1)."""

from __future__ import annotations

import time

import numpy as np

from Navik_VLA.data.generation.benchmark.sim_depth_scenes import SimDepthFrame
from Navik_VLA.data.generation.teachers.geometry_teacher import GeometryTeacher
from Navik_VLA.metrics.quality import BoundaryF1, GeometryErrors


class TeacherBenchmark:
    """Runs each teacher on the same frames and reports the mean over frames of
    ``depth_abs_rel``, ``depth_boundary_f1``, ``normal_deg``, ``normal_boundary_f1`` and the time
    per frame. A pixel counts when both the teacher and the renderer have a depth there."""

    def __init__(self, frames: list[SimDepthFrame]) -> None:
        self.frames = frames

    def score(self, teacher: GeometryTeacher) -> dict[str, float]:
        started = time.perf_counter()
        labels = teacher.infer(np.stack([f.rgb for f in self.frames]))
        seconds = (time.perf_counter() - started) / len(self.frames)
        rows = []
        for i, frame in enumerate(self.frames):
            valid = labels.valid[i] & np.isfinite(frame.depth) & (frame.depth > 0)
            rows.append(
                [
                    GeometryErrors.depth_abs_rel(labels.depth[i], frame.depth, valid),
                    BoundaryF1.depth(labels.depth[i], frame.depth, valid),
                    GeometryErrors.normal_deg(labels.normal[i], frame.normal, valid),
                    BoundaryF1.normal(labels.normal[i], frame.normal, valid),
                ]
            )
        mean = np.nanmean(np.array(rows), axis=0)
        names = ("depth_abs_rel", "depth_boundary_f1", "normal_deg", "normal_boundary_f1")
        return {**dict(zip(names, map(float, mean), strict=True)), "seconds_per_frame": seconds}
