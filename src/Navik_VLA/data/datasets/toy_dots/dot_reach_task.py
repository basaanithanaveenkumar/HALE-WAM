"""Go to the dot the instruction names."""

from __future__ import annotations

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError


class DotReachTask:
    """An image with a red and a blue dot, an instruction naming one, and a straight path to it.

    The robot state is the start position (x, y in ``[-0.8, 0.8]``); the answer is ``horizon``
    positions on the line from there to the named dot. Samples are drawn from torch's global
    random generator, so ``torch.manual_seed`` fixes them.

    Args:
        horizon: actions per chunk.
        image_size: side of the square image.

    Raises:
        NavikVLAConfigError: for a non-positive size.
    """

    ACTION_DIM = 2
    STATE_DIM = 2
    VOCABULARY = 2  # "red", "blue"

    def __init__(self, horizon: int = 32, image_size: int = 32) -> None:
        if horizon <= 0 or image_size <= 0:
            raise NavikVLAConfigError(
                f"horizon and image_size must be positive, got {(horizon, image_size)}"
            )
        self.horizon, self.image_size = horizon, image_size

    def batch(self, size: int) -> dict[str, torch.Tensor]:
        """``image [B, 3, H, H]``, ``instruction [B]``, ``state [B, 2]``, ``actions [B, horizon, 2]``."""
        # 1. Two dots; channel 0 shows the red one, channel 2 the blue one.
        grid = torch.linspace(-1, 1, self.image_size)
        ys, xs = torch.meshgrid(grid, grid, indexing="ij")
        dots = torch.rand(size, 2, 2) * 1.6 - 0.8  # [B, colour, (x, y)]
        distance = (xs - dots[..., 0, None, None]) ** 2 + (
            ys - dots[..., 1, None, None]
        ) ** 2  # [B, 2, H, H]
        blob = torch.exp(-distance / 0.02)
        image = torch.stack(
            [blob[:, 0], torch.zeros_like(blob[:, 0]), blob[:, 1]], dim=1
        )  # [B, 3, H, H]
        # 2. Which dot to go to, and where the robot starts.
        instruction = torch.randint(0, self.VOCABULARY, (size,))  # [B]
        state = torch.rand(size, self.STATE_DIM) * 1.6 - 0.8  # [B, 2]
        # 3. The demonstration: the straight path from the start to the named dot.
        goal = dots[torch.arange(size), instruction]  # [B, 2]
        share = torch.linspace(0, 1, self.horizon).view(1, -1, 1)  # [1, T, 1]
        actions = state[:, None] * (1 - share) + goal[:, None] * share  # [B, T, 2]
        return {"image": image, "instruction": instruction, "state": state, "actions": actions}
