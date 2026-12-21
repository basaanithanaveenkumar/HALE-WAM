"""Everything the animation draws about one moment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShowcasePrediction:
    """One moment and what the model made of it. Images are RGB ``uint8`` ``[H, W, 3]``.

    Args:
        instruction: the task or question given to the model.
        context: the observed frames, oldest first.
        future: the frames the data records after the moment; they are not drawn, their number is how
            many the model is asked for. Empty when the data has none.
        sampling: per predicted frame, the images after 0, 1, ... N MeanFlow steps.
        state: the robot state ``[S]``.
        true_actions: the recorded ``[T, D]``, or ``None`` when no action is asked for; gives the chunk
            length and which values carry data, and is never drawn.
        predicted_actions: ``[T, D]``, or ``None`` when the model produced none.
        footnote: where the prediction comes from, shown on every frame.
        predicted_answer: the model's reply.
        seconds: position of this moment in its episode, ``None`` without a time axis.
    """

    instruction: str
    context: list[np.ndarray]
    future: list[np.ndarray]
    sampling: list[list[np.ndarray]]
    state: np.ndarray
    true_actions: np.ndarray | None
    predicted_actions: np.ndarray | None
    footnote: str
    predicted_answer: str = ""
    seconds: float | None = None
    num_cameras: int = 1
    sampling_depth: list[list[np.ndarray]] | None = None
    gt_depth: list[np.ndarray] | None = None
    action_dim_mask: np.ndarray | None = None
    state_history: np.ndarray | None = None
    horizon_seconds: float = 3.0
    history_horizon_seconds: float = 1.0

    @property
    def num_steps(self) -> int:
        """MeanFlow steps behind every predicted frame; 0 without predicted frames."""
        return len(self.sampling[0]) - 1 if self.sampling else 0
