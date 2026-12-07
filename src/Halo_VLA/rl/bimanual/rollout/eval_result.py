"""Outcome of an evaluation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalResult:
    """Success rate, and mean steps of the successful episodes (NaN when none succeeded)."""

    success_rate: float
    steps_to_success: float
    episodes: int

    def __str__(self) -> str:
        return (f"success {self.success_rate:.1%} over {self.episodes} episodes, "
                f"{self.steps_to_success:.0f} steps to success")
