"""Unit test for HaloVLM + SpatialLifter forward/backward and trainable projector."""

from __future__ import annotations

import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.halo_vla import HaloVLM


def test_halo_vlm_with_simple_bev_lifting_and_projector_grads() -> None:
    """HaloVLM with simple_bev lifting runs forward/backward, logs metrics, trains projector."""
    cfg = HaloVLMConfig(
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
        lifting_type="simple_bev",
        lifting_channels=16,
        lifting_resolution=(4, 4, 2),
        lifting_num_layers=1,
        lifting_num_heads=4,
        gradient_checkpointing=False,
    )
    model = HaloVLM(cfg)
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
