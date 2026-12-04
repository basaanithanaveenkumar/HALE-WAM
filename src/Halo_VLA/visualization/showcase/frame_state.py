"""Where the animation is at one instant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: the five phases, in the order the model works
PHASES = ("OBSERVE", "DECODE", "WRITE", "IMAGINE", "ACT")
OBSERVE, DECODE, WRITE, IMAGINE, ACT = range(len(PHASES))


@dataclass(frozen=True)
class FrameState:
    """Everything that moves.

    Args:
        phase: index into :data:`PHASES`.
        observed: observation frame on screen.
        inputs: share of the input tokens that reached the decoder, 0 to 1.
        decoded: share of the decoder's token rows already processed, 0 to 1.
        words: words of the predicted reply written so far.
        queries: share of the future frames already requested from the DiT, 0 to 1.
        picture: the predicted-future picture, ``None`` before anything is predicted.
        future_label: caption of that picture.
        horizon: share of the predicted time span covered, 0 to 1.
        revealed: predicted action steps drawn so far.
        flow: position of the dots travelling along the wires, 0 to 1.
    """

    phase: int
    observed: int
    inputs: float = 0.0
    decoded: float = 0.0
    words: int = 0
    queries: float = 0.0
    picture: np.ndarray | None = None
    future_label: str = ""
    horizon: float = 0.0
    revealed: int = 0
    flow: float = 0.0
