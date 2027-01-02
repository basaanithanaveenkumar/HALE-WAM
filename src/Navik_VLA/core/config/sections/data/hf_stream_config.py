"""Hugging Face per-robot streaming dataset settings under ``data.hf_stream``."""

from __future__ import annotations

from typing import Literal

from Navik_VLA.core.config.sections.base import VLASection


class HFStreamConfig(VLASection):
    """Per-robot and LIBERO suite streaming dataset settings on Hugging Face Hub."""

    ARGS = {
        "robot": "hf_robot",
        "repo_id": "hf_repo_id",
        "stage": "hf_stage",
        "egocentric_config": "egocentric_config",
        "libero_suite": "libero_suite",
        "include_wrist_camera": "libero_wrist_camera",
    }

    robot: str = "bimanual_panda"
    repo_id: str | None = None
    stage: Literal["pretrain", "midtrain", "finetune"] = "pretrain"
    egocentric_config: str = "default"
    libero_suite: str = "all"
    include_wrist_camera: bool = True
