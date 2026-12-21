"""Disjoint embodiment action/state slot mapping for multi-robot VLA training."""

from __future__ import annotations

import numpy as np
import torch


class EmbodimentSlots:
    """Packs each embodiment's native action/state vector into a disjoint slot of a 70-D vector.

    Prevents dimension collision across incompatible physical spaces:
    - ``egocentric`` (human hand 20-D): ``[0:20]``
    - ``airbot_mmk2`` (dual-arm + torso + head 36-D): ``[20:56]``
    - ``simulation_bc`` / ``aloha`` (bimanual ALOHA 2 14-D): ``[56:70]``

    When ``total_dim`` is smaller than a slot's end (legacy 14-D / 20-D / 36-D configs),
    falls back gracefully to ``[0 : min(native_dim, total_dim)]``.
    """

    UNIFIED_DIM: int = 70
    SLOTS: dict[str, tuple[int, int]] = {
        "egocentric": (0, 20),
        "airbot_mmk2": (20, 56),
        "simulation_bc": (56, 70),
        "aloha": (56, 70),
    }

    @classmethod
    def slice_for(cls, embodiment: str, total_dim: int) -> tuple[int, int]:
        """Return ``(start, end)`` index range for ``embodiment`` inside a ``total_dim`` vector."""
        if embodiment not in cls.SLOTS:
            end = min(max(0, int(total_dim)), int(total_dim))
            return 0, end
        start, stop = cls.SLOTS[embodiment]
        native = stop - start
        if total_dim >= stop:
            return start, stop
        return 0, min(native, max(0, int(total_dim)))

    @classmethod
    def pack(cls, vec: list[float] | np.ndarray, embodiment: str, total_dim: int) -> np.ndarray:
        """Place ``vec`` into its disjoint embodiment slot inside a zero-padded ``[total_dim]`` array."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        out = np.zeros(int(total_dim), dtype=np.float32)
        start, stop = cls.slice_for(embodiment, int(total_dim))
        width = min(stop - start, arr.size)
        if width > 0:
            out[start : start + width] = arr[:width]
        return out

    @classmethod
    def mask(cls, embodiment: str, total_dim: int) -> torch.Tensor:
        """Return a float32 mask ``[total_dim]`` with ``1.0`` on the active embodiment slot."""
        m = torch.zeros(int(total_dim), dtype=torch.float32)
        start, stop = cls.slice_for(embodiment, int(total_dim))
        if stop > start:
            m[start:stop] = 1.0
        return m
