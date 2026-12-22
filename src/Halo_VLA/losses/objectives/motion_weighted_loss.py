"""Motion-weighted foreground-focused pixel loss for world-model frame prediction."""

from __future__ import annotations

from typing import Literal

from torch import Tensor, nn


class MotionWeightedLoss(nn.Module):
    """Weight pixel reconstruction error by ground-truth motion relative to an anchor frame.

    Static background pixels receive weight ``1.0`` while pixels moving by at least ``tau``
    between ``anchor`` and ``target`` receive weight ``1.0 + alpha``. The weighted error is
    normalized by the mean weight so overall loss scale stays stable across frames.
    """

    def __init__(
        self,
        alpha: float = 4.0,
        tau: float = 0.15,
        mode: Literal["l1", "mse"] = "l1",
    ) -> None:
        super().__init__()
        if alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        if mode not in ("l1", "mse"):
            raise ValueError(f"mode must be 'l1' or 'mse', got {mode!r}")
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.mode = mode

    def forward(self, pred: Tensor, target: Tensor, anchor: Tensor) -> Tensor:
        """Compute motion-weighted loss over ``pred``, ``target``, ``anchor`` of shape ``(B, C, H, W)``."""
        # Step 1: measure per-pixel motion magnitude between anchor and future target.
        motion = (target.float() - anchor.float()).abs().mean(dim=1, keepdim=True)  # (B, 1, H, W)
        # Step 2: compute foreground weight in [1, 1 + alpha].
        weight = 1.0 + self.alpha * (motion / self.tau).clamp(0.0, 1.0)  # (B, 1, H, W)
        # Step 3: compute elementwise reconstruction error in float32.
        diff = pred.float() - target.float()  # (B, C, H, W)
        err = diff.abs() if self.mode == "l1" else diff.pow(2)  # (B, C, H, W)
        # Step 4: return mean-weight-normalized foreground-focused scalar loss.
        return (err * weight).mean() / weight.mean().clamp(min=1e-6)  # ()
