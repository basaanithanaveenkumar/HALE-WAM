"""Times operations on an accelerator, where calls return before the work is done."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import numpy as np
import torch

from Navik_VLA.core.device import synchronize
from Navik_VLA.core.exceptions import EvaluationError
from Navik_VLA.metrics.performance.latency_stats import LatencyStats


class LatencyMeter:
    """Warm-up calls, then timed calls that wait for the device.

    Operations measured together are interleaved (one call of each per round), so a machine that
    slows down or speeds up during the measurement affects all of them alike.

    Args:
        device: where the operations run.
        repeats: timed rounds.
        warmup: untimed rounds first.

    Raises:
        EvaluationError: for fewer than one timed round.
    """

    def __init__(self, device: torch.device, repeats: int = 30, warmup: int = 3) -> None:
        if repeats < 1 or warmup < 0:
            raise EvaluationError(f"need repeats >= 1 and warmup >= 0, got {(repeats, warmup)}")
        self.device, self.repeats, self.warmup = device, repeats, warmup

    def _once(self, operation: Callable[[], object]) -> float:
        synchronize(self.device)
        started = time.perf_counter()
        operation()
        synchronize(self.device)
        return (time.perf_counter() - started) * 1000.0

    def measure(self, operations: Mapping[str, Callable[[], object]]) -> dict[str, LatencyStats]:
        """Time every named operation."""
        # 1. Warm up: first calls compile kernels and fill caches.
        for _ in range(self.warmup):
            for operation in operations.values():
                self._once(operation)
        # 2. Time them in turn.
        samples: dict[str, list[float]] = {name: [] for name in operations}
        for _ in range(self.repeats):
            for name, operation in operations.items():
                samples[name].append(self._once(operation))
        # 3. Summarise. The median ignores the occasional stall.
        return {
            name: LatencyStats(
                float(np.median(values)),
                float(np.percentile(values, 90)),
                float(np.min(values)),
                self.repeats,
            )
            for name, values in samples.items()
        }
