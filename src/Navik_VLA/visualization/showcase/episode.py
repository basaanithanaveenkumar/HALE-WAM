"""What the moments of one animation share."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction


@dataclass(frozen=True)
class Episode:
    """Moments of one animation and what they have in common.

    Args:
        moments: predictions in time order.
        history_seconds, future_seconds: time covered before and predicted after a moment.
        duration: length of the episode in seconds, ``None`` without a time axis.
        aspect: width over height of the original camera pictures.
        decoder: what the middle block shows.
        state_low, state_high: range of every state value over the episode; without them each
            bar is the value's magnitude relative to the largest seen.
    """

    moments: list[ShowcasePrediction] = field(default_factory=list)
    history_seconds: float | None = None
    future_seconds: float | None = None
    duration: float | None = None
    aspect: float = 16 / 9
    decoder: DecoderInfo = field(default_factory=DecoderInfo)
    state_low: np.ndarray | None = None
    state_high: np.ndarray | None = None
