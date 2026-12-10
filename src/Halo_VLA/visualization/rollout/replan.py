"""What the model saw and produced each time it looked at the scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Replan:
    """One call of the policy. Images are RGB ``uint8 [H, W, 3]``.

    Args:
        step: the simulator step at which the model looked.
        history: the input frames, oldest first.
        future: the frames the model generated.
        reply: the text the model wrote.
        chunk: the predicted joint targets ``[chunk_size, D]``.
    """

    step: int
    history: list[np.ndarray]
    future: list[np.ndarray]
    reply: str
    chunk: np.ndarray
