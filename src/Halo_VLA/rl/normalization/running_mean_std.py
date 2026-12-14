"""Mean and variance of a stream of arrays."""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    """Merges batch statistics exactly (Chan et al.), so the order of batches does not matter.

    Args:
        shape: shape of one item.
    """

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4  # a tiny prior count keeps the first division finite

    def update(self, batch: np.ndarray) -> None:
        """Add ``batch`` of shape ``[B, *shape]``."""
        batch = np.asarray(batch, np.float64)
        mean, var, count = batch.mean(axis=0), batch.var(axis=0), batch.shape[0]
        delta, total = mean - self.mean, self.count + count
        self.mean = self.mean + delta * count / total
        self.var = (
            self.var * self.count + var * count + delta**2 * self.count * count / total
        ) / total
        self.count = total

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict) -> None:
        self.mean, self.var, self.count = state["mean"], state["var"], state["count"]
