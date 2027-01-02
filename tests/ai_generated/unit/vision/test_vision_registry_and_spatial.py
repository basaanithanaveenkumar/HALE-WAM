"""Unit tests for plug-and-play vision encoders (FastViT, spatial grid extraction)."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.vision_encoders import (
    VISION_ENCODERS,
    build_vision_encoder,
    encode_spatial_features,
    tokens_to_spatial_grid,
)


def test_fastvit_t8_tokens_and_spatial() -> None:
    """FastViT-T8 builds offline, emits 2D spatial maps and flattened patch tokens."""
    assert "fastvit_t8" in VISION_ENCODERS
    assert "fastvit_sa12" in VISION_ENCODERS
    assert "internvit_300m" in VISION_ENCODERS
    assert "dinov2_small" in VISION_ENCODERS
    cfg = NavikVLMConfig(vision_encoder="fastvit_t8", vision_pretrained=False, img_size=224)
    encoder, info = build_vision_encoder(cfg)
    x = torch.randn(1, 3, 224, 224)
    tokens = encoder(x)
    spatial = encode_spatial_features(encoder, x)
    assert tokens.dim() == 3
    assert spatial.dim() == 4
    assert tokens.shape[-1] == info.output_dim == spatial.shape[1]
    assert tokens.shape[1] == spatial.shape[2] * spatial.shape[3]


def test_tokens_to_spatial_grid_drops_cls() -> None:
    """Leading CLS token is stripped so (B, 1 + 14*14, C) reshapes to (B, C, 14, 14)."""
    tokens = torch.randn(2, 197, 384)
    grid = tokens_to_spatial_grid(tokens)
    assert grid.shape == (2, 384, 14, 14)


def test_video_spatiotemporal_context_preserves_order_and_patches() -> None:
    """Multi-frame video clips retain every spatial patch and frame-order identity in DiT context."""
    from Navik_VLA.nn.models.navik_vla import NavikVLM

    cfg = NavikVLMConfig(
        vision_encoder="fastvit_t8",
        vision_pretrained=False,
        img_size=224,
        emb_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        lifting_type="tpvformer",
        lifting_resolution=(4, 4, 2),
        lifting_channels=32,
        lifting_num_layers=1,
        lifting_num_heads=2,
        lifting_output_triplanes=True,
        dit_depth=1,
        dit_num_heads=4,
        dit_hidden_size=64,
        action_dim=4,
        state_dim=4,
        gradient_checkpointing=False,
    )
    model = NavikVLM(cfg).eval()
    f0 = torch.zeros(1, 3, 224, 224)
    f1 = torch.ones(1, 3, 224, 224)
    video_a = torch.stack([f0, f1], dim=1)  # [1, 2, 3, 224, 224]
    video_b = torch.stack([f1, f0], dim=1)  # swapped order
    ids = torch.tensor([[cfg.image_token_id, cfg.image_token_id, cfg.state_token_id, cfg.action_token_id]])
    mask = torch.ones_like(ids)
    states = torch.zeros(1, 1, 4)

    with torch.no_grad():
        _, _, ctx_a, _ = model(video_a, ids, mask, states)
        _, _, ctx_b, _ = model(video_b, ids, mask, states)
        vit_ctx_a = model.encode_visual_context_from_past_vit(video_a)
        vit_ctx_b = model.encode_visual_context_from_past_vit(video_b)

    expected_tokens = 2 * model.config.vision_num_tokens
    assert ctx_a.shape == (1, expected_tokens, cfg.emb_dim)
    assert vit_ctx_a.shape == (1, expected_tokens, cfg.emb_dim)
    assert not torch.allclose(ctx_a, ctx_b)
    assert not torch.allclose(vit_ctx_a, vit_ctx_b)
