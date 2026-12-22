"""Projects predicted 6-DoF camera ego-motion twists into the DiT conditioning space."""

from __future__ import annotations

import torch
import torch.nn as nn


class EgoMotionEmbedder(nn.Module):
    """MLP embedding 6-DoF relative camera motion ``(dx, dy, dz, wx, wy, wz)`` into ``out_dim``.

    The final linear layer is zero-initialized so enabling explicit ego-motion conditioning
    starts as an exact identity perturbation on top of the existing ``frame_conditions``.
    """

    def __init__(self, in_dim: int = 6, out_dim: int = 512, hidden_dim: int = 256) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.input_projection = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.SiLU()
        self.output_projection = nn.Linear(hidden_dim, out_dim)

        # Zero-init so enabling ego_motion_condition_dit does not disrupt pretrained checkpoints.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, ego_motion: torch.Tensor) -> torch.Tensor:
        """Embed ``ego_motion [N, 6]`` into conditioning residuals ``[N, out_dim]``."""
        # Step 1: cast to float32 and normalize the 6-DoF twist.
        hidden = self.norm(ego_motion.float())  # [N, 6]
        # Step 2: expand to hidden width and apply non-linearity.
        hidden = self.input_projection(hidden)  # [N, 6] -> [N, hidden_dim]
        hidden = self.activation(hidden)  # [N, hidden_dim]
        # Step 3: project to DiT conditioning width (zero-initialized).
        return self.output_projection(hidden)  # [N, hidden_dim] -> [N, out_dim]
