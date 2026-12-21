"""The summary of repeated timings of one operation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LatencyStats:
    """Milliseconds over ``repeats`` timed calls."""

    median_ms: float
    p90_ms: float
    min_ms: float
    repeats: int
