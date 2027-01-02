"""VLA Viz Config."""

from __future__ import annotations

from Navik_VLA.core.config.sections.base import VLASection


class VLAVizConfig(VLASection):
    """Per-step and per-epoch visualization toggles under ``viz``."""

    ARGS = {
        "every_n_steps": "vis_every",
        "max_videos": "vis_max_videos",
        "pace": "vis_pace",
        "diffusion_steps": "vis_diffusion_steps",
        "every_epoch": "vis_every_epoch",
        "after_training": "vis_after_training",
        "quadrant": "vis_quadrant",
        "rollout_model_view": "vis_rollout_model_view",
        "world_model_action": "vis_world_model_action",
        "rollout_task": "vis_rollout_task",
        "attention_rollout": "vis_attention_rollout",
        "generate_text": "vis_generate_text",
        "gripper_init_offset": "vis_gripper_init_offset",
    }

    every_n_steps: int = 10                # 0 = disabled
    every_epoch: bool = True               # render quadrant + rollout GIFs at end of every epoch
    after_training: bool = False           # render all visualizations once when training finishes
    quadrant: bool = True
    rollout_model_view: bool = True
    world_model_action: bool = True
    rollout_task: bool = True
    attention_rollout: bool = True
    generate_text: bool = True             # autoregressive caption ("predicted answer") in the GIFs; off = much faster on MPS
    max_videos: int = 4
    pace: float = 1.0                      # above 1 is slower
    diffusion_steps: int | None = None     # MeanFlow steps in the GIFs; None = dit.num_sample_steps
    gripper_init_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # [dx, dy, dz] m mirrored (±dx, dy, dz) for viz rollouts
