"""The demonstrations on disk."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Navik_VLA.core.exceptions import DatasetNotFoundError


@dataclass
class DemoDataset:
    """Successful demonstrations, all episodes joined.

    Attributes:
        obs: ``[N, 33]`` observations.
        act: ``[N, 14]`` expert actions.
        episode_lengths: ``[E]`` steps per episode; they sum to ``N``.
    """

    obs: np.ndarray
    act: np.ndarray
    episode_lengths: np.ndarray

    def save(self, path: str | Path) -> None:
        """Write a uncompressed ``.npz`` file, creating its folder."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            np.savez(handle, obs=self.obs, act=self.act, ep_len=self.episode_lengths)

    @classmethod
    def load(cls, path: str | Path) -> DemoDataset:
        """Read a file written by :meth:`save`.

        Raises:
            DatasetNotFoundError: when there is no file at ``path``.
        """
        if not Path(path).is_file():
            raise DatasetNotFoundError(f"no demos at {path}; run the 'demos' command first")
        with np.load(path) as data:
            return cls(data["obs"], data["act"], data["ep_len"])

    def returns(self, gamma: float) -> np.ndarray:
        """Discounted return ``[N]``: every demo ends with reward 1 on its last step."""
        return np.concatenate(
            [gamma ** np.arange(length)[::-1] for length in self.episode_lengths]
        ).astype(np.float32)
