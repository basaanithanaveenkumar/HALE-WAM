"""One Depth Anything 3 network, loaded from its Hugging Face repository (Apache-2.0 presets)."""

from __future__ import annotations

import json

import numpy as np
import torch
from hale_core.exceptions import MissingDependencyError
from loguru import logger

_INSTALL_HINT = (
    "Depth Anything 3 is not installed. It is a submodule: "
    "git submodule update --init ext_pkgs/Depth-Anything-3 && "
    "uv pip install --no-deps -e ext_pkgs/Depth-Anything-3 && uv pip install omegaconf addict einops"
)
#: the networks work on sizes divisible by their ViT patch
PATCH = 14
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DA3Network:
    """Builds the network from DA3's own config and loads its weights directly.

    DA3's high-level ``api`` module also imports its export tools (COLMAP, glTF, video), which
    pull in heavy, CUDA-oriented packages; labelling needs none of them, so they are skipped.

    Args:
        repo_id: for example ``depth-anything/DA3-BASE`` (Apache-2.0).
        device: where the network runs.
    """

    def __init__(self, repo_id: str, device: torch.device) -> None:
        try:
            from depth_anything_3.cfg import create_object, load_config
            from depth_anything_3.registry import MODEL_REGISTRY
        except ImportError as exc:
            raise MissingDependencyError("depth_anything_3", _INSTALL_HINT) from exc
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        name = json.loads(open(hf_hub_download(repo_id, "config.json")).read())["model_name"]
        self.net = create_object(load_config(MODEL_REGISTRY[name])).eval()
        state = load_file(hf_hub_download(repo_id, "model.safetensors"))
        state = {key.removeprefix("model."): value for key, value in state.items()}
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        # The checkpoints leave out the auxiliary ray head, which depth does not use.
        if unexpected or any("_aux" not in key for key in missing):
            raise RuntimeError(f"{repo_id}: missing {missing}, unexpected {unexpected}")
        self.net.to(device)
        self.device, self.repo_id = device, repo_id
        logger.info("loaded {} ({}) on {}", repo_id, name, device)

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, size: int) -> dict[str, torch.Tensor]:
        """``uint8 [N, H, W, 3]`` -> outputs at ``size x size``: ``depth [N, size, size]`` and,
        when the network has them, ``intrinsics [N, 3, 3]`` (pixels at ``size``) and ``sky``."""
        if size % PATCH:
            raise ValueError(f"size must be a multiple of {PATCH}, got {size}")
        pixels = torch.from_numpy(np.ascontiguousarray(frames)).to(self.device)
        pixels = pixels.permute(0, 3, 1, 2).float() / 255.0  # [N, 3, H, W]
        pixels = torch.nn.functional.interpolate(
            pixels, size=(size, size), mode="bicubic", align_corners=False
        )
        mean = torch.tensor(IMAGENET_MEAN, device=self.device)[:, None, None]
        std = torch.tensor(IMAGENET_STD, device=self.device)[:, None, None]
        pixels = (pixels.clamp(0, 1) - mean) / std
        # every frame is its own single-view scene: [N, 1, 3, size, size]
        out = self.net(pixels[:, None], None, None, [], False, False, "first")
        result = {"depth": out["depth"][:, 0].float()}
        if out.get("intrinsics") is not None:
            result["intrinsics"] = out["intrinsics"][:, 0].float()
        if out.get("sky") is not None:
            result["sky"] = out["sky"][:, 0].float()
        return result
