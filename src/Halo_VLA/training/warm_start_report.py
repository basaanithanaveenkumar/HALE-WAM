"""Summary counters returned by :class:`WarmStartLoader`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WarmStartReport:
    """Tensor-level accounting for cross-stage checkpoint warm-starts."""

    loaded: int
    transferred_partial: int
    skipped_mismatched: int
    missing: int
    unexpected: int
