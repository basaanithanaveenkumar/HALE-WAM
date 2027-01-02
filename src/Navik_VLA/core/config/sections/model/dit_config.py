"""DiT video / depth / flow predictor."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Navik_VLA.core.config.sections.base import VLASection


class DiTConfig(VLASection):
    """DiT video / depth / flow predictor."""

    OVERRIDES = {"patch_size": "dit_patch_size", "hidden_size": "dit_hidden_size", "depth": "dit_depth",
                 "num_heads": "dit_num_heads", "mlp_ratio": "dit_mlp_ratio", "dropout": "dit_dropout",
                 "num_sample_steps": "dit_num_sample_steps",
                 "meanflow_ratio": "meanflow_ratio", "meanflow_time_mean": "meanflow_time_mean",
                 "meanflow_time_std": "meanflow_time_std",
                 "meanflow_adaptive_power": "meanflow_adaptive_power",
                 "meanflow_adaptive_eps": "meanflow_adaptive_eps",
                 "meanflow_warmup_steps": "meanflow_warmup_steps",
                 "spatial_highway_channels": "dit_spatial_highway_channels",
                 "spatial_highway_gate_init": "dit_spatial_highway_gate_init",
                 "dino_alignment": "dit_dino_alignment",
                 "decoder_type": "dit_decoder_type",
                 "upsampler": "dit_upsampler",
                 "dino_pca_dim": "dit_dino_pca_dim",
                 "dino_temporal_stack": "dit_dino_temporal_stack",
                 "timestep_shift": "dit_timestep_shift",
                 "modality_decoders": "dit_modality_decoders",
                 "spatial_cross_attn": "dit_spatial_cross_attn",
                 "temporal_attn": "dit_temporal_attn",
                 "cfg_dropout_prob": "dit_cfg_dropout_prob"}

    patch_size: int = 8
    hidden_size: int = 512
    depth: int = 8
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    num_sample_steps: int = 4
    meanflow_ratio: float = 0.25
    meanflow_time_mean: float = -0.4
    meanflow_time_std: float = 1.0
    meanflow_adaptive_power: float = 0.5
    meanflow_adaptive_eps: float = 1e-3
    meanflow_warmup_steps: int = Field(200, ge=0)
    #: present-frame spatial highway input channels (0 = disabled, 3 = RGB)
    spatial_highway_channels: int = Field(0, ge=0)
    spatial_highway_gate_init: float = 0.1
    dino_alignment: Literal["repa", "joint_flow"] = "repa"
    decoder_type: Literal["patch_linear", "conv_decoder", "dino_latent_decoder", "dino_latent_flow"] = "patch_linear"
    upsampler: Literal["bilinear", "dysample"] = "bilinear"
    dino_pca_dim: int = Field(128, ge=1)
    dino_temporal_stack: int = Field(1, ge=1)
    timestep_shift: float = Field(1.0, gt=0.0)
    modality_decoders: bool = True
    spatial_cross_attn: bool = True
    temporal_attn: bool = True
    cfg_dropout_prob: float = Field(0.0, ge=0.0, lt=1.0)
