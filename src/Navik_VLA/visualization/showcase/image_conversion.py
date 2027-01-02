"""Dataset tensors as pictures."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.data.generation.geometry_encoding import depth_to_display

#: the normalisation of the dataset images
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def to_rgb(image: torch.Tensor) -> np.ndarray:
    """Convert ``[3, H, W]`` RGB, ``[1, H, W]`` depth, ``[2, H, W]`` flow, or multi-target
    tensors into a visual ``uint8`` RGB picture ``[H, W, 3]``."""
    tensor = image.detach().float().cpu()
    ch = tensor.size(0)
    if ch == 1:
        rgb_norm = depth_to_display(tensor.unsqueeze(0), IMAGE_MEAN, IMAGE_STD)[0]
    elif ch == 2:
        dx, dy = tensor[0], tensor[1]
        mag = torch.sqrt(dx.pow(2) + dy.pow(2) + 1e-8)
        scale = mag.max().clamp(min=1e-4)
        u = (0.5 + 0.5 * dx / scale).clamp(0, 1)
        v = (0.5 + 0.5 * dy / scale).clamp(0, 1)
        m = (mag / scale).clamp(0, 1)
        rgb = torch.stack([u, v, m], dim=0)
        return (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    elif ch == 4:
        rgb_norm = depth_to_display(tensor[:1].unsqueeze(0), IMAGE_MEAN, IMAGE_STD)[0]
    elif ch > 3:
        rgb_norm = tensor[:3]
    else:
        rgb_norm = tensor
    pixels = rgb_norm * torch.tensor(IMAGE_STD)[:, None, None]
    pixels = (pixels + torch.tensor(IMAGE_MEAN)[:, None, None]).clamp(0, 1)
    return (pixels.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
