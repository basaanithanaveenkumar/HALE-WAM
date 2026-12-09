"""MoGe-2 (MIT) as the depth-and-normal teacher: metric depth, normals and a validity mask."""

from __future__ import annotations

import numpy as np
import torch
from hale_core.exceptions import MissingDependencyError
from loguru import logger

from Halo_VLA.data_gen.teachers import GEOMETRY_TEACHERS
from Halo_VLA.data_gen.teachers.geometry_teacher import GeometryTeacher
from Halo_VLA.device import get_device

_INSTALL_HINT = (
    "MoGe is not installed. On macOS and CPU-only machines install the v2 release without its "
    "CUDA-only extras: pip install --no-deps 'git+https://github.com/microsoft/MoGe.git@07444410f1' "
    "'utils3d @ git+https://github.com/EasternJournalist/utils3d.git' click"
)


@GEOMETRY_TEACHERS.register_module(name="moge2")
class MoGeTeacher(GeometryTeacher):
    """MoGe-2 ViT-L with normals (331M parameters); runs on CUDA, Apple GPU (MPS) and CPU.

    Args:
        model_id: Hugging Face id of the checkpoint.
        batch_size: frames per forward pass (the model is memory hungry, keep it small).
        device: torch device; the best available one when ``None``.
    """

    def __init__(
        self, model_id: str = "Ruicheng/moge-2-vitl-normal", batch_size: int = 4, device: str | None = None
    ) -> None:
        try:
            from moge.model.v2 import MoGeModel
        except ImportError as exc:
            raise MissingDependencyError("moge", _INSTALL_HINT) from exc
        self.batch_size = batch_size
        self.device = torch.device(device) if device else get_device()
        logger.info("loading geometry teacher {} on {}", model_id, self.device)
        self.model = MoGeModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def infer(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """See :meth:`GeometryTeacher.infer`."""
        depths, normals, valids = [], [], []
        for start in range(0, len(frames), self.batch_size):
            chunk = frames[start : start + self.batch_size]  # [b, H, W, 3] uint8
            pixels = torch.from_numpy(chunk).to(self.device).permute(0, 3, 1, 2).float() / 255.0  # [b, 3, H, W]
            out = self.model.infer(pixels)  # dict of batched tensors
            depths.append(out["depth"].float().cpu().numpy())  # [b, H, W]
            normals.append(out["normal"].float().cpu().numpy())  # [b, H, W, 3]
            valids.append(out["mask"].cpu().numpy().astype(bool))  # [b, H, W]
        return np.concatenate(depths), np.concatenate(normals), np.concatenate(valids)
