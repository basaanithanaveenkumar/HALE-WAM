"""VLA Viz Config."""

from __future__ import annotations

from Halo_VLA.config.sections.base import VLASection


class VLAVizConfig(VLASection):
    ARGS = {"every_n_steps": "vis_every", "max_videos": "vis_max_videos", "pace": "vis_pace", "diffusion_steps": "vis_diffusion_steps"}

    every_n_steps: int = 10                # 0 = disabled
    max_videos: int = 4
    pace: float = 1.0                      # above 1 is slower
    diffusion_steps: int | None = None     # MeanFlow steps in the GIFs; None = dit.num_sample_steps
