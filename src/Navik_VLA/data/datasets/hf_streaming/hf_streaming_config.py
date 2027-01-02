"""Configuration for per-robot and LIBERO Hugging Face streaming datasets."""

from __future__ import annotations

from dataclasses import dataclass

ROBOT_DEFAULT_REPOS: dict[str, str] = {
    "aloha": "naveenkumarbasaanitha/hale-wam-aloha",
    "g1": "naveenkumarbasaanitha/hale-wam-g1",
    "droid": "naveenkumarbasaanitha/hale-wam-droid",
    "libero": "HuggingFaceVLA/libero",
    "libero_all": "HuggingFaceVLA/libero",
    "libero_spatial": "lerobot/libero_spatial_image",
    "libero_object": "lerobot/libero_object_image",
    "libero_goal": "lerobot/libero_goal_image",
    "libero_10": "lerobot/libero_10_image",
    "libero_100": "HuggingFaceVLA/libero",
    "libero_pi": "physical-intelligence/libero",
}

LIBERO_SUITE_REPOS: dict[str, str] = {
    "all": "HuggingFaceVLA/libero",
    "spatial": "lerobot/libero_spatial_image",
    "object": "lerobot/libero_object_image",
    "goal": "lerobot/libero_goal_image",
    "10": "lerobot/libero_10_image",
    "100": "HuggingFaceVLA/libero",
    "pi": "physical-intelligence/libero",
}


@dataclass
class HFStreamingConfig:
    """Settings for :class:`StreamingRobotDataset`, :class:`StreamingEgocentricDataset`, and :class:`StreamingLiberoDataset`."""

    repo_id: str | None = None
    robot: str = "aloha"
    stage: str = "pretrain"  # pretrain | midtrain | finetune
    streaming: bool = True
    libero_suite: str = "all"  # all | spatial | object | goal | 10 | 100 | pi
    include_wrist_camera: bool = True

    img_size: int = 224
    max_seq_len: int = 256
    action_dim: int = 14
    state_dim: int = 14
    num_sample_frames: int = 3
    num_predict_frames: int = 9
    num_world_tokens_per_frame: int = 1
    num_action_query_tokens: int = 1
    frame_stride: int = 5
    prediction_horizon_seconds: float | None = None
    history_horizon_seconds: float | None = None
    stride_horizon_seconds: float | None = None
    action_horizon: int = 16
    all_moments: bool = True
    max_samples: int | None = 2000
    max_episodes: int | None = None
    shuffle_buffer: int = 256
    seed: int = 42
    prefetch_factor: int = 2
    persistent_workers: bool = True

    action_tokens: bool = False
    action_token_bins: int = 256
    action_token_steps: int | None = None

    #: "auto" hands the lifter measured intrinsics / poses (simulator, or GeoCalib for real video); "none" keeps its fallback rig
    camera_source: str = "none"
    geocalib_weights: str = "pinhole"

    tokenizer_name: str = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
    prompt_template: str = "auto"
    system_prompt: str | None = None
    llm_backbone: str | None = None
    img_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    img_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    system_prefix: str = "<|im_start|>system\n"
    human_prefix: str = "<|im_start|>user\n"
    assistant_prefix: str = "<|im_start|>assistant\n"
    turn_end: str = "<|im_end|>\n"

    def resolved_repo_id(self) -> str:
        """Return explicit ``repo_id`` or the per-robot / LIBERO suite public HF dataset repo."""
        if self.repo_id:
            return self.repo_id
        if self.robot == "libero" or self.robot.startswith("libero_"):
            suite_key = self.libero_suite if self.robot == "libero" else self.robot.removeprefix("libero_")
            return LIBERO_SUITE_REPOS.get(suite_key, ROBOT_DEFAULT_REPOS.get(self.robot, LIBERO_SUITE_REPOS["all"]))
        return ROBOT_DEFAULT_REPOS.get(self.robot, ROBOT_DEFAULT_REPOS["aloha"])
