"""DROID Config."""

from __future__ import annotations

from dataclasses import dataclass

# DROID action space: 7-DoF delta end-effector control + gripper
DROID_ACTION_DIM = 7


# DROID state: 7 joint positions + 7 Cartesian EE pose (xyz + rpy + gripper)
DROID_STATE_DIM = 14


# Configuration
@dataclass
class DROIDConfig:
    """Hyper-parameters for DROID -> Navik-VLA batches."""

    data_root: str  # local clone root

    tokenizer_name: str = "HuggingFaceTB/cosmo2-tokenizer"
    img_size: int = 224
    img_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    img_std: tuple[float, ...] = (0.229, 0.224, 0.225)

    max_seq_len: int = 512
    max_action_len: int = 256
    action_horizon: int = 16      # actions to predict from the current moment (the model's chunk)
    action_dim: int = DROID_ACTION_DIM
    state_dim: int = DROID_STATE_DIM

    # Which camera view to use for the main image stream.
    # Must be a key present under videos/<camera_key>/
    camera: str = "observation.images.exterior_image_1_left"

    # Window sampling
    num_sample_frames: int = 5    # context frames fed as model input
    num_predict_frames: int = 5   # future frames returned as DiT targets
    num_world_tokens_per_frame: int = 1
    num_action_query_tokens: int = 1
    frame_stride: int = 6         # temporal stride between sampled frames
    min_episode_length: int = 12  # skip very short episodes

    # Episodes per chunk directory (default matches lerobot droid_100)
    episodes_per_chunk: int = 1000

    # Conversation template (LLaMA-Factory style or legacy ChatML prefix defaults)
    prompt_template: str = "auto"
    llm_backbone: str | None = None
    system_prefix: str = "<|im_start|>system\n"
    human_prefix: str = "<|im_start|>user\n"
    assistant_prefix: str = "<|im_start|>assistant\n"
    turn_end: str = "<|im_end|>\n"

    max_samples: int | None = None
    seed: int = 42

    # Behaviour cloning options; all off keeps the original behaviour.
    normalize: bool = False       # standardise actions and states per joint (meta/joint_stats.json)
    frame_cache_dir: str | None = None   # decode videos once to disk instead of holding them in memory
    all_moments: bool = False     # also use the first and last moments, with the window's ends repeated

    # Several cameras in one sample (the first is the primary one): their frames are stacked
    # camera-major, and the world model predicts every camera's future frames.
    cameras: tuple[str, ...] | None = None
    # Depth-action consistency: also return the joint positions at every predicted moment and the
    # observed depth now (needs a dataset from hale-wam-sim-replay and geometry_teacher "sim").
    consistency: bool = False

    # Internal - populated from meta/info.json
    fps: float = 15.0
