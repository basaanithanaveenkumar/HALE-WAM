"""MoGe-2 as a depth-and-normal teacher: metric depth, normals and a validity mask.

Licence: MoGe's code is MIT, but the ``moge-2-vitl-normal`` weights are CC-BY-NC-SA-4.0 (the
model card, checked 2026-12-11), so they are for non-commercial research only and are not the
default; the Hugging Face repository no longer serves the file, so an earlier download is used.
"""

from __future__ import annotations

import numpy as np
import torch
from hale_core.exceptions import MissingDependencyError
from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.data.generation.teachers import GEOMETRY_TEACHERS
from Navik_VLA.data.generation.teachers.geometry_labels import GeometryLabels
from Navik_VLA.data.generation.teachers.geometry_teacher import GeometryTeacher

_INSTALL_HINT = (
    "MoGe is a submodule: git submodule update --init ext_pkgs/MoGe ext_pkgs/utils3d && "
    "uv pip install --no-deps -e ext_pkgs/MoGe -e ext_pkgs/utils3d && uv pip install click"
)


@GEOMETRY_TEACHERS.register_module(name="moge2")
class MoGeTeacher(GeometryTeacher):
    """MoGe-2 ViT-L with normals (331M parameters); runs on CUDA, Apple GPU (MPS) and CPU.

    Args:
        model_id: Hugging Face id, or a local ``model.pt``.
        batch_size: frames per forward pass (the model is memory hungry, keep it small).
        device: torch device; the best available one when ``None``.
    """

    def __init__(
        self,
        model_id: str = "Ruicheng/moge-2-vitl-normal",
        batch_size: int = 4,
        device: str | None = None,
    ) -> None:
        try:
            from moge.model.v2 import MoGeModel
        except ImportError as exc:
            raise MissingDependencyError("moge", _INSTALL_HINT) from exc
        logger.warning(
            "MoGe-2 weights are CC-BY-NC-SA-4.0: non-commercial use only; the default teacher is da3"
        )
        self.batch_size = batch_size
        self.device = resolve_device(device)
        self.model = MoGeModel.from_pretrained(self._weights(model_id)).to(self.device).eval()

    @staticmethod
    def _weights(model_id: str) -> str:
        """A local file: the given path, or the copy downloaded before the file was withdrawn."""
        if model_id.endswith(".pt"):
            return model_id
        from pathlib import Path

        from huggingface_hub.constants import HF_HUB_CACHE

        # Any downloaded revision will do: the current one no longer has the file. (The cache
        # scanner skips this repository, because its "main" now names a revision never fetched.)
        snapshots = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "snapshots"
        cached = [str(p) for p in sorted(snapshots.glob("*/model.pt")) if p.exists()]
        if not cached:
            raise NavikVLAConfigError(
                f"{model_id} no longer serves model.pt and no earlier download is cached; "
                "pass a local model.pt or use the da3 teacher"
            )
        return cached[0]

    @torch.no_grad()
    def infer(self, frames: np.ndarray) -> GeometryLabels:
        """See :meth:`GeometryTeacher.infer`."""
        depths, normals, valids, focals = [], [], [], []
        width = frames.shape[2]
        for start in range(0, len(frames), self.batch_size):
            chunk = frames[start : start + self.batch_size]  # [b, H, W, 3] uint8
            pixels = (
                torch.from_numpy(chunk).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            )  # [b, 3, H, W]
            out = self.model.infer(pixels)  # dict of batched tensors
            depths.append(out["depth"].float().cpu().numpy())  # [b, H, W]
            normals.append(out["normal"].float().cpu().numpy())  # [b, H, W, 3]
            valids.append(out["mask"].cpu().numpy().astype(bool))  # [b, H, W]
            focals.append(
                out["intrinsics"][:, 0, 0].float().cpu().numpy() * width
            )  # normalised -> pixels
        return GeometryLabels(*(np.concatenate(x) for x in (depths, normals, valids, focals)))
