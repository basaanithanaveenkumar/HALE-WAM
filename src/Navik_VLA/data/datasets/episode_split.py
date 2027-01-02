"""Deterministic, zero-leakage episode-ID train/validation splitter for streaming datasets."""

from __future__ import annotations

import hashlib
from typing import Literal

_VALID_SPLITS = ("all", "train", "val")


class EpisodeSplit:
    """Assigns each episode ID deterministically to train or validation by SHA-256 hash."""

    def __init__(
        self,
        split: Literal["all", "train", "val"] = "all",
        val_fraction: float = 0.0,
        seed: int = 0,
    ) -> None:
        if split not in _VALID_SPLITS:
            raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")
        if not 0.0 <= float(val_fraction) < 1.0:
            raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")
        if split == "val" and float(val_fraction) == 0.0:
            raise ValueError("split='val' requires val_fraction > 0.0")
        self.split = split
        self.val_fraction = float(val_fraction)
        self.seed = int(seed)

    def is_validation_episode(self, episode_id: int | str) -> bool:
        """Return ``True`` when ``episode_id`` hashes into the held-out validation bucket."""
        if self.val_fraction == 0.0:
            return False
        digest = hashlib.sha256(f"{self.seed}:{episode_id}".encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return bucket < self.val_fraction

    def includes(self, episode_id: int | str) -> bool:
        """Return ``True`` if ``episode_id`` belongs to this split."""
        if self.split == "all":
            return True
        is_val = self.is_validation_episode(episode_id)
        return is_val if self.split == "val" else not is_val
