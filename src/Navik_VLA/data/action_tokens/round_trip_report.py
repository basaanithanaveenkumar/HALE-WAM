"""How much information the tokens lose, per action value."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer


@dataclass(frozen=True)
class RoundTripReport:
    """Errors of ``decode(encode(a))`` against ``a``, in the action's own units.

    Args:
        names: one per value.
        mean_error, max_error: over all frames.
        max_error_in_range: over values inside the bounds; at most half a bin.
        clipped_fraction: share of values outside the bounds, which are clipped.
        half_bin: half the bin width, the error bound inside the range.
        frames, episodes: how much data was measured.
    """

    names: list[str]
    mean_error: list[float]
    max_error: list[float]
    max_error_in_range: list[float]
    clipped_fraction: list[float]
    half_bin: list[float]
    frames: int
    episodes: int

    @classmethod
    def measure(
        cls, tokenizer: ActionTokenizer, actions: np.ndarray, names: list[str], episodes: int
    ) -> RoundTripReport:
        error = np.abs(tokenizer.decode(tokenizer.encode(actions)) - actions)
        inside = (actions >= tokenizer.low) & (actions <= tokenizer.high)
        return cls(
            names=names,
            mean_error=error.mean(axis=0).tolist(),
            max_error=error.max(axis=0).tolist(),
            max_error_in_range=np.where(inside, error, 0).max(axis=0).tolist(),
            clipped_fraction=(~inside).mean(axis=0).tolist(),
            half_bin=(tokenizer.bin_width / 2).tolist(),
            frames=len(actions),
            episodes=episodes,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def table(self) -> str:
        """A Markdown table, one row per action value."""
        rows = [
            "| value | half bin | mean error | max error in range | max error | clipped |",
            "|---|---|---|---|---|---|",
        ]
        for i, name in enumerate(self.names):
            rows.append(
                f"| {name} | {self.half_bin[i]:.2e} | {self.mean_error[i]:.2e} | "
                f"{self.max_error_in_range[i]:.2e} | {self.max_error[i]:.2e} | "
                f"{self.clipped_fraction[i]:.1%} |"
            )
        return "\n".join(rows)
