"""One line of the study: a model and the way it is sampled."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from Navik_VLA.nn.models.visual_prediction.mean_flow import VelocityFn

#: how a sampler walks from noise to a picture
SAMPLERS = ("flow_matching", "mean_flow")


@dataclass(frozen=True)
class StudyArm:
    """A label, a sampler and how to get the network's velocity for a dataset moment.

    Attributes:
        label: name in the chart and the table.
        sampler: ``"flow_matching"`` (Euler on the instantaneous velocity) or ``"mean_flow"``.
        velocity_for: ``batch -> u(z, r, t)`` for the frames of that moment, as a batch of ``F`` pictures.
    """

    label: str
    sampler: str
    velocity_for: Callable[[dict], VelocityFn]
