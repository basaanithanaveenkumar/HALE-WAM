"""What the model saw and produced each time it looked at the scene."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Replan:
    """One call of the policy. Images are RGB ``uint8 [H, W, 3]``.

    Args:
        step: the simulator step at which the model looked.
        history: the input frames, oldest first.
        future: the RGB frames the model generated.
        reply: the text the model wrote.
        chunk: the predicted joint targets ``[chunk_size, D]``.
        future_depth: optional colour-coded depth frames predicted alongside RGB.
    """

    step: int
    history: list[np.ndarray]
    future: list[np.ndarray]
    reply: str
    chunk: np.ndarray
    future_depth: list[np.ndarray] = field(default_factory=list)
    gt_chunk: np.ndarray | None = None
    gt_future: list[np.ndarray] = field(default_factory=list)
    gt_future_depth: list[np.ndarray] = field(default_factory=list)
    state_history: np.ndarray | None = None
