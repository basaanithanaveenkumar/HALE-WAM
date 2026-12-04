"""DiT video / depth / flow predictor."""

from __future__ import annotations

from Halo_VLA.config.sections.base import VLASection


class DiTConfig(VLASection):
    """DiT video / depth / flow predictor."""

    OVERRIDES = {"patch_size": "dit_patch_size", "hidden_size": "dit_hidden_size", "depth": "dit_depth",
                 "num_heads": "dit_num_heads", "mlp_ratio": "dit_mlp_ratio", "num_sample_steps": "dit_num_sample_steps",
                 "meanflow_ratio": "meanflow_ratio", "meanflow_time_mean": "meanflow_time_mean",
                 "meanflow_time_std": "meanflow_time_std",
                 "meanflow_adaptive_power": "meanflow_adaptive_power",
                 "meanflow_adaptive_eps": "meanflow_adaptive_eps"}

    patch_size: int = 8
    hidden_size: int = 512
    depth: int = 8
    num_heads: int = 8
    mlp_ratio: float = 4.0
    num_sample_steps: int = 4
    meanflow_ratio: float = 0.25
    meanflow_time_mean: float = 0.0
    meanflow_time_std: float = 1.6
    meanflow_adaptive_power: float = 0.5
    meanflow_adaptive_eps: float = 1e-3
