"""Unit test for NavikVLM + SpatialLifter forward/backward and trainable projector."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM


def _tiny_cfg(**overrides) -> NavikVLMConfig:
    base = dict(
        emb_dim=64,
        img_size=64,
        patch_size=16,
        vit_num_layers=1,
        vit_num_heads=4,
        vit_mlp_dim=64,
        dec_num_layers=1,
        dec_num_heads=4,
        dec_mlp_dim=64,
        use_moe=False,
        enable_visual_dit=False,
        action_dim=4,
        state_dim=4,
        action_chunk_size=4,
        action_hidden_dims=(64, 32),
        state_hidden_dims=(32, 64),
        flow_hidden_dim=128,
        flow_time_embed_dim=32,
        vision_freeze=True,
        lifting_channels=16,
        lifting_resolution=(4, 4, 2),
        lifting_num_layers=1,
        lifting_num_heads=4,
        gradient_checkpointing=False,
    )
    base.update(overrides)
    return NavikVLMConfig(**base)


def test_navik_vlm_with_simple_bev_lifting_and_projector_grads() -> None:
    """NavikVLM with simple_bev lifting runs forward/backward, logs metrics, trains projector."""
    cfg = _tiny_cfg(lifting_type="simple_bev")
    model = NavikVLM(cfg)
    images = torch.randn(1, 1, 3, 64, 64)
    input_ids = torch.tensor([[cfg.image_token_id, cfg.state_token_id, 10, 11, cfg.action_token_id]])
    attention_mask = torch.ones_like(input_ids)
    states = torch.randn(1, 1, 4)

    logits, action_hiddens, _, _ = model(images, input_ids, attention_mask, states)
    assert model.last_lifting_metrics
    assert all(k.startswith("lifting/") for k in model.last_lifting_metrics)

    loss = logits.pow(2).mean() + action_hiddens.pow(2).mean()
    loss.backward()

    proj_grads = [p.grad for p in model.image_projector.parameters() if p.requires_grad]
    assert proj_grads and all(g is not None for g in proj_grads)


def test_navik_vlm_with_tpvformer_triplanes_and_three_projectors() -> None:
    """NavikVLM with TPVFormer emits xy/xz/yz planes into 3 distinct trainable projectors."""
    cfg = _tiny_cfg(lifting_type="tpvformer", lifting_output_triplanes=True)
    model = NavikVLM(cfg)
    assert model.image_projector is None
    assert model.triplane_projectors is not None
    assert set(model.triplane_projectors.keys()) == {"xy", "xz", "yz"}
    assert cfg.vision_num_tokens == 4 * 4 + 4 * 2 + 4 * 2  # 32 tokens across 3 planes

    images = torch.randn(1, 1, 3, 64, 64)
    input_ids = torch.tensor([[cfg.image_token_id, cfg.state_token_id, 10, 11, cfg.action_token_id]])
    attention_mask = torch.ones_like(input_ids)
    states = torch.randn(1, 1, 4)

    logits, action_hiddens, _, _ = model(images, input_ids, attention_mask, states)
    for name in ("xy", "xz", "yz"):
        assert f"lifting/proj_{name}_norm" in model.last_lifting_metrics
        assert any(k.startswith(f"lifting/{name}_") for k in model.last_lifting_metrics)
    assert "lifting/inter_plane_cosine_sim" in model.last_lifting_metrics

    loss = logits.pow(2).mean() + action_hiddens.pow(2).mean()
    loss.backward()

    for name in ("xy", "xz", "yz"):
        grads = [p.grad for p in model.triplane_projectors[name].parameters() if p.requires_grad]
        assert grads and all(g is not None for g in grads), f"no grad for projector {name}"
    emb_grads = [p.grad for p in model.plane_type_embeddings.parameters()]
    assert emb_grads and all(g is not None for g in emb_grads)


def test_navik_vlm_triplanes_share_original_2d_image_features() -> None:
    """When lifting_share_image_features=True, raw 2D projected tokens join the 3 tri-planes."""
    cfg = _tiny_cfg(
        lifting_type="tpvformer",
        lifting_output_triplanes=True,
        lifting_share_image_features=True,
    )
    model = NavikVLM(cfg)
    assert model.triplane_projectors is not None
    assert model.raw_image_projector is not None
    assert model.raw_image_type_embedding is not None
    tri_tokens = 4 * 4 + 4 * 2 + 4 * 2  # 32
    raw_tokens = (64 // 16) ** 2  # 16
    assert cfg.vision_num_tokens == tri_tokens + raw_tokens

    images = torch.randn(1, 2, 3, 64, 64)
    input_ids = torch.tensor(
        [[cfg.image_token_id, cfg.image_token_id, cfg.state_token_id, 10, cfg.action_token_id]]
    )
    attention_mask = torch.ones_like(input_ids)
    states = torch.randn(1, 1, 4)

    logits, action_hiddens, _, _ = model(images, input_ids, attention_mask, states)
    assert "lifting/proj_2d_norm" in model.last_lifting_metrics

    loss = logits.pow(2).mean() + action_hiddens.pow(2).mean()
    loss.backward()

    raw_grads = [p.grad for p in model.raw_image_projector.parameters() if p.requires_grad]
    assert raw_grads and all(g is not None for g in raw_grads)
    assert model.raw_image_type_embedding.grad is not None

    past_ctx = model.encode_visual_context_from_past_vit(images)
    assert past_ctx.shape == (1, 2 * (tri_tokens + raw_tokens), cfg.emb_dim)
