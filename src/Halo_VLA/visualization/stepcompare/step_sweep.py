"""Everything one comparison shows: a frame sampled by both methods at several step counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StepSweep:
    """One predicted frame, sampled from the same noise by both methods.

    Attributes:
        instruction: the task, for the title.
        steps: the step counts tried, ascending.
        observed: the last observed frame, ``[H, W, 3]`` uint8.
        truth: the recorded next frame.
        reference: flow matching at ``reference_steps`` steps: the converged answer.
        reference_steps: steps behind ``reference``.
        flow_matching, mean_flow: one picture per entry of ``steps``.
        psnr_flow_matching, psnr_mean_flow: their closeness to ``reference`` in dB.
    """

    instruction: str
    steps: tuple[int, ...]
    observed: np.ndarray
    truth: np.ndarray
    reference: np.ndarray
    reference_steps: int
    flow_matching: list[np.ndarray]
    mean_flow: list[np.ndarray]
    psnr_flow_matching: list[float]
    psnr_mean_flow: list[float]

    def matching_steps(self, index: int) -> int | None:
        """Fewest flow-matching steps that are as close to the reference as MeanFlow at ``steps[index]``.

        ``None`` when none of the step counts tried gets there.
        """
        target = self.psnr_mean_flow[index]
        for steps, score in zip(self.steps, self.psnr_flow_matching):
            if score >= target:
                return steps
        return None
