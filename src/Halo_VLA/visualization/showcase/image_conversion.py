"""Dataset tensors as pictures."""

from __future__ import annotations

import numpy as np
import torch

#: the normalisation of the dataset images
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def to_rgb(image: torch.Tensor) -> np.ndarray:
    """A normalised ``[3, H, W]`` tensor as an RGB ``uint8`` picture ``[H, W, 3]``."""
    pixels = image.detach().float().cpu() * torch.tensor(IMAGE_STD)[:, None, None]
    pixels = (pixels + torch.tensor(IMAGE_MEAN)[:, None, None]).clamp(0, 1)
    return (pixels.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
