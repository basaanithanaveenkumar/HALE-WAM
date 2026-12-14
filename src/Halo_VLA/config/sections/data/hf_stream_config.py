"""Hugging Face per-robot streaming dataset settings under ``data.hf_stream``."""

from __future__ import annotations

from typing import Literal

from Halo_VLA.config.sections.base import VLASection


class HFStreamConfig(VLASection):
    """Per-robot streaming dataset (ALOHA, G1, or DROID) on Hugging Face Hub."""

    ARGS = {
        "robot": "hf_robot",
        "repo_id": "hf_repo_id",
        "stage": "hf_stage",
        "egocentric_config": "egocentric_config",
    }

    robot: Literal["aloha", "g1", "droid"] = "aloha"
    repo_id: str | None = None
    stage: Literal["pretrain", "midtrain", "finetune"] = "pretrain"
    egocentric_config: str = "egodex_test"
