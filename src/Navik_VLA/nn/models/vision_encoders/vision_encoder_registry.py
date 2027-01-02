"""Registry of vision encoders selectable by ``config.vision_encoder``, and the factory."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from hale_core.registry import NamedRegistry

from Navik_VLA.core.exceptions import NavikVLAConfigError

from .hf_vision_encoder import HFVisionEncoder, tokens_to_spatial_grid
from .timm_vision_encoder import TimmVisionEncoder
from .vision_encoder_info import VisionEncoderInfo

#: Default Hub repos for the pretrained encoders.
DEFAULT_HF_ENCODERS = {
    "siglip": "google/siglip-base-patch16-224",          # Zhai et al., 2023 (450M SmolVLA family)
    "siglip2": "google/siglip2-base-patch16-224",        # Tschannen et al., 2025
    "clip": "openai/clip-vit-base-patch16",              # Radford et al., 2021
    "dinov2_small": "facebook/dinov2-small",             # 22M, accurate spatial VLA features
    "dinov2_base": "facebook/dinov2-base",               # 86M, high-resolution geometric cues
    "internvit_300m": "OpenGVLab/InternViT-300M-448px-V2_5",  # 300M compact ViT for VLAs
}

#: Default timm backbones (small edge/mobile convolutional & hybrid vision models).
DEFAULT_TIMM_ENCODERS = {
    "fastvit_t8": "fastvit_t8",       # ~3.17M params, EdgeVLA-scale real-time inference
    "fastvit_sa12": "fastvit_sa12",   # ~10.41M params, FastViT with stage-4 self-attention
    "convnext_tiny": "convnext_tiny", # ~27.82M params, modern isotropic conv spatial extractor
    "eva02_tiny": "eva02_tiny_patch14_224",
}

#: Apache-2.0 Meta Perception Encoder (PE-Core, PE-Lang, PE-Spatial) variants via ``timm``.
DEFAULT_PE_ENCODERS = {
    "pe_core_tiny": "vit_pe_core_tiny_patch16_384",
    "pe_core_small": "vit_pe_core_small_patch16_384",
    "pe_core_base": "vit_pe_core_base_patch16_224",
    "pe_core_large": "vit_pe_core_large_patch14_336",
    "pe_core_gigantic": "vit_pe_core_gigantic_patch14_448",
    "pe_lang_large": "vit_pe_lang_large_patch14_448",
    "pe_lang_gigantic": "vit_pe_lang_gigantic_patch14_448",
    "pe_spatial_tiny": "vit_pe_spatial_tiny_patch16_512",
    "pe_spatial_small": "vit_pe_spatial_small_patch16_512",
    "pe_spatial_base": "vit_pe_spatial_base_patch16_512",
    "pe_spatial_large": "vit_pe_spatial_large_patch14_448",
    "pe_spatial_gigantic": "vit_pe_spatial_gigantic_patch14_448",
}

#: name -> builder ``(config, freeze) -> (encoder, info or None)``; ``None`` means "measure it".
VISION_ENCODERS = NamedRegistry("vision encoder")
EncoderBuilder = Callable[..., tuple[nn.Module, VisionEncoderInfo | None]]


@VISION_ENCODERS.register_module(name="navik_vit")
@VISION_ENCODERS.register_module(name="vit")
def _build_vit(config, freeze: bool) -> tuple[nn.Module, VisionEncoderInfo]:
    """The built-in ``VisTransformer``, trained from scratch at ``emb_dim`` width."""
    from Navik_VLA.nn.models.backbones import VisTransformer

    encoder = VisTransformer(
        img_size=config.img_size, p_size=config.patch_size, in_chans=config.in_chans,
        emb_dim=config.emb_dim, num_layers=config.vit_num_layers, num_heads=config.vit_num_heads,
        mlp_dim=config.vit_mlp_dim, drop_fact=config.vit_drop,
    )
    if freeze:
        encoder.requires_grad_(False)
    return encoder, VisionEncoderInfo(config.emb_dim, (config.img_size // config.patch_size) ** 2)


def _build_hub(kind: str) -> EncoderBuilder:
    def build(config, freeze: bool) -> tuple[nn.Module, None]:
        model_id = config.vision_model_id or DEFAULT_HF_ENCODERS[kind]
        return HFVisionEncoder(kind, model_id, config.img_size, freeze), None

    build.__doc__ = f"A pretrained Hugging Face {kind} vision tower (frozen by default)."
    return build


def _build_timm(kind: str, *, resize_to_native: bool | None = None) -> EncoderBuilder:
    defaults = {**DEFAULT_TIMM_ENCODERS, **DEFAULT_PE_ENCODERS}

    def build(config, freeze: bool) -> tuple[nn.Module, None]:
        model_name = config.vision_model_id or defaults.get(kind, kind)
        pretrained = getattr(config, "vision_pretrained", True)
        return TimmVisionEncoder(
            model_name, config.img_size, freeze, pretrained=pretrained, resize_to_native=resize_to_native
        ), None

    build.__doc__ = f"A timm vision backbone ({kind}) with 2D spatial maps for lifting."
    return build


for _hf_name in DEFAULT_HF_ENCODERS:
    VISION_ENCODERS.register_module(name=_hf_name, module=_build_hub(_hf_name))

for _timm_name in DEFAULT_TIMM_ENCODERS:
    VISION_ENCODERS.register_module(name=_timm_name, module=_build_timm(_timm_name))

for _pe_name in DEFAULT_PE_ENCODERS:
    VISION_ENCODERS.register_module(name=_pe_name, module=_build_timm(_pe_name, resize_to_native=True))

VISION_ENCODERS.register_module(name="timm", module=_build_timm("timm"))


#: every registered encoder name
ENCODER_TYPES = tuple(VISION_ENCODERS)


def encode_features_and_spatial(
    encoder: nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(tokens_2d [B, N, C], spatial_map [B, C, H_f, W_f])`` in one backbone pass."""
    if hasattr(encoder, "forward_spatial"):
        spatial = encoder.forward_spatial(images)
        tokens = spatial.flatten(2).transpose(1, 2).contiguous()
        return tokens, spatial
    tokens = encoder(images)
    return tokens, tokens_to_spatial_grid(tokens)


def encode_spatial_features(encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Extract ``(B, C, H_f, W_f)`` spatial maps from any registered vision encoder."""
    return encode_features_and_spatial(encoder, images)[1]


def build_vision_encoder(config) -> tuple[nn.Module, VisionEncoderInfo]:
    """The encoder ``config.vision_encoder`` selects, plus its token width and count."""
    kind = config.vision_encoder
    if kind not in VISION_ENCODERS:
        raise NavikVLAConfigError(f"vision_encoder must be one of {list(VISION_ENCODERS)}, got {kind!r}")
    encoder, info = VISION_ENCODERS.get(kind)(config, config.resolved_vision_freeze)
    if info is not None:
        return encoder, info
    with torch.no_grad():
        was_training = encoder.training
        encoder.eval()
        tokens = encoder(torch.zeros(1, config.in_chans, config.img_size, config.img_size))
        encoder.train(was_training)
    return encoder, VisionEncoderInfo(int(tokens.shape[-1]), int(tokens.shape[1]))
