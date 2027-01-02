"""Unit tests for Apache-2.0 Meta Perception Encoder (PE-Core, PE-Lang, PE-Spatial) variants."""

from __future__ import annotations

import pytest
import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.sections.vision.vision_config import VisionConfig
from Navik_VLA.nn.models.vision_encoders import (
    DEFAULT_PE_ENCODERS,
    VISION_ENCODERS,
    build_vision_encoder,
    encode_features_and_spatial,
)

EXPECTED_PE_KEYS: tuple[str, ...] = (
    "pe_core_tiny",
    "pe_core_small",
    "pe_core_base",
    "pe_core_large",
    "pe_core_gigantic",
    "pe_lang_large",
    "pe_lang_gigantic",
    "pe_spatial_tiny",
    "pe_spatial_small",
    "pe_spatial_base",
    "pe_spatial_large",
    "pe_spatial_gigantic",
)


def test_all_twelve_pe_variants_registered_and_validated() -> None:
    for key in EXPECTED_PE_KEYS:
        assert key in DEFAULT_PE_ENCODERS
        assert key in VISION_ENCODERS
        sec = VisionConfig.model_validate({"choice": key, "image_size": 224, "pretrained": False})
        assert sec.train_arguments()["vision_encoder"] == key


@pytest.mark.parametrize(
    ("encoder_key", "expected_dim", "expected_grid"),
    [
        ("pe_core_tiny", 192, (24, 24)),
        ("pe_core_small", 384, (24, 24)),
        ("pe_core_base", 768, (14, 14)),
        ("pe_spatial_tiny", 192, (32, 32)),
        ("pe_spatial_small", 384, (32, 32)),
    ],
)
def test_pe_encoders_auto_resize_and_emit_spatial_maps(
    encoder_key: str, expected_dim: int, expected_grid: tuple[int, int]
) -> None:
    cfg = NavikVLMConfig(vision_encoder=encoder_key, vision_pretrained=False, img_size=224)
    encoder, info = build_vision_encoder(cfg)
    x = torch.randn(1, 3, 224, 224)
    tokens, spatial = encode_features_and_spatial(encoder, x)

    assert info.output_dim == expected_dim
    assert spatial.shape == (1, expected_dim, *expected_grid)
    assert tokens.shape == (1, expected_grid[0] * expected_grid[1], expected_dim)
