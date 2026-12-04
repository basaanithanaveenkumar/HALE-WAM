"""Registry of vision encoders selectable by ``config.vision_encoder``, and the factory."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
from Halo_VLA.exceptions import HaloVLAConfigError
from hale_core.registry import NamedRegistry

from .hf_vision_encoder import HFVisionEncoder
from .vision_encoder_info import VisionEncoderInfo

#: Default Hub repos for the pretrained encoders (both checked on the Hub).
DEFAULT_HF_ENCODERS = {
    "siglip": "google/siglip-base-patch16-224",  # Zhai et al., 2023, arXiv:2303.15343
    "clip": "openai/clip-vit-base-patch16",  # Radford et al., 2021, arXiv:2103.00020
}

#: name -> builder ``(config, freeze) -> (encoder, info or None)``; ``None`` means "measure it".
VISION_ENCODERS = NamedRegistry("vision encoder")
EncoderBuilder = Callable[..., tuple[nn.Module, VisionEncoderInfo | None]]


@VISION_ENCODERS.register_module(name="vit")
def _build_vit(config, freeze: bool) -> tuple[nn.Module, VisionEncoderInfo]:
    """The built-in ``VisTransformer``, trained from scratch at ``emb_dim`` width."""
    from Halo_VLA.nn.backbones import VisTransformer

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


VISION_ENCODERS.register_module(name="siglip", module=_build_hub("siglip"))
VISION_ENCODERS.register_module(name="clip", module=_build_hub("clip"))


#: every registered encoder name
ENCODER_TYPES = tuple(VISION_ENCODERS)


def build_vision_encoder(config) -> tuple[nn.Module, VisionEncoderInfo]:
    """The encoder ``config.vision_encoder`` selects, plus its token width and count.

    * ``vit`` (default): the built-in ``VisTransformer`` - trained from scratch, ``emb_dim`` wide.
    * ``siglip`` / ``clip``: pretrained Hub towers (frozen by default).

    When the builder cannot state the token count it is measured with one dummy forward pass,
    so it is exact. New encoders are added by registering a builder in :data:`VISION_ENCODERS`.

    Raises:
        HaloVLAConfigError: for an unregistered ``vision_encoder``.
    """
    # 1. Look up the builder for the configured encoder.
    kind = config.vision_encoder
    if kind not in VISION_ENCODERS:
        raise HaloVLAConfigError(f"vision_encoder must be one of {ENCODER_TYPES}, got {kind!r}")
    # 2. Build it; some builders already know their output shape.
    encoder, info = VISION_ENCODERS.get(kind)(config, config.resolved_vision_freeze)
    if info is not None:
        return encoder, info
    # 3. Otherwise run one blank image to measure token width and count.
    with torch.no_grad():
        was_training = encoder.training
        encoder.eval()
        tokens = encoder(torch.zeros(1, config.in_chans, config.img_size, config.img_size))
        encoder.train(was_training)
    return encoder, VisionEncoderInfo(int(tokens.shape[-1]), int(tokens.shape[1]))
