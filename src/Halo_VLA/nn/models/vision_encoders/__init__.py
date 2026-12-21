"""Selectable vision encoders (built-in ViT, SigLIP/SigLIP2, CLIP, DINOv2, InternViT-300M, FastViT, Perception Encoder, timm)."""

from .hf_vision_encoder import HFVisionEncoder, tokens_to_spatial_grid
from .timm_vision_encoder import TimmVisionEncoder
from .vision_encoder_info import VisionEncoderInfo
from .vision_encoder_registry import (
    DEFAULT_HF_ENCODERS,
    DEFAULT_PE_ENCODERS,
    DEFAULT_TIMM_ENCODERS,
    ENCODER_TYPES,
    VISION_ENCODERS,
    build_vision_encoder,
    encode_features_and_spatial,
    encode_spatial_features,
)

__all__ = [
    "DEFAULT_HF_ENCODERS",
    "DEFAULT_PE_ENCODERS",
    "DEFAULT_TIMM_ENCODERS",
    "ENCODER_TYPES",
    "HFVisionEncoder",
    "TimmVisionEncoder",
    "VISION_ENCODERS",
    "VisionEncoderInfo",
    "build_vision_encoder",
    "encode_features_and_spatial",
    "encode_spatial_features",
    "tokens_to_spatial_grid",
]
