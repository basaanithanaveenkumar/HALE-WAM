"""Configuration for per-robot Hugging Face streaming datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

ROBOT_DEFAULT_REPOS: dict[str, str] = {
    "aloha": "naveenkumarbasaanitha/hale-wam-aloha",
    "g1": "naveenkumarbasaanitha/hale-wam-g1",
    "droid": "naveenkumarbasaanitha/hale-wam-droid",
}


@dataclass
class HFStreamingConfig:
    """Settings for :class:`StreamingRobotDataset`."""

    repo_id: Optional[str] = None
    robot: str = "aloha"
    stage: str = "pretrain"  # pretrain | midtrain | finetune
    streaming: bool = True

    img_size: int = 224
    max_seq_len: int = 256
    action_dim: int = 14
    state_dim: int = 14
    num_sample_frames: int = 3
    num_predict_frames: int = 5
    frame_stride: int = 5
    action_horizon: int = 16
    all_moments: bool = True
    max_samples: Optional[int] = 2000
    shuffle_buffer: int = 256
    seed: int = 42

    action_tokens: bool = False
    action_token_bins: int = 256
    action_token_steps: Optional[int] = None

    tokenizer_name: str = "LiquidAI/LFM3-1.7B"
    img_mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    img_std: Tuple[float, ...] = (0.229, 0.224, 0.225)
    system_prefix: str = "<|im_start|>system\n"
    human_prefix: str = "<|im_start|>user\n"
    assistant_prefix: str = "<|im_start|>assistant\n"
    turn_end: str = "<|im_end|>\n"

    def resolved_repo_id(self) -> str:
        """Return explicit ``repo_id`` or the per-robot public HF dataset repo."""
        if self.repo_id:
            return self.repo_id
        return ROBOT_DEFAULT_REPOS.get(self.robot, ROBOT_DEFAULT_REPOS["aloha"])
