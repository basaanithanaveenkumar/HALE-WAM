"""Unit tests for the ACT-style Flow Matching Action Chunking Transformer and DiT sizing."""

from __future__ import annotations

import torch

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.sections.model.flow_config import FlowConfig
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.blocks.act_flow_block import ACTFlowBlock
from Navik_VLA.nn.blocks.heads import FlowActionDecoder
from Navik_VLA.nn.blocks.heads.sde_flow_sampler import SDEFlowSampler


def test_act_flow_decoder_forward_and_sde_compatibility() -> None:
    torch.manual_seed(7)
    dec = FlowActionDecoder(
        action_dim_flat=16 * 14,
        obs_dim=512,
        hidden_dim=128,
        time_embed_dim=64,
        prediction="data",
        chunk_size=16,
        action_dim=14,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
    )
    assert len(dec.blocks) == 2
    assert all(isinstance(block, ACTFlowBlock) for block in dec.blocks)

    x_t = torch.randn(3, 16 * 14)
    t = torch.rand(3)
    obs = torch.randn(3, 512)
    out = dec(x_t, t, obs)
    assert out.shape == (3, 16 * 14)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    assert dec.action_out_proj.weight.grad is not None

    sampler = SDEFlowSampler(num_steps=4, sigma=0.1, schedule="cosine")
    roll = sampler.sample(dec.predict_velocity, obs, flat_dim=16 * 14, n_trajectories=3)
    assert roll["samples"].shape == (3, 3, 16 * 14)
    assert roll["log_probs"].shape == (3, 3)
    assert torch.isfinite(roll["log_probs"]).all()
    torch.testing.assert_close(roll["probs"].sum(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)


def test_act_flow_decoder_and_dit_parameter_scales() -> None:
    flow_cfg = FlowConfig(
        hidden_dim=768,
        time_embed_dim=128,
        num_layers=4,
        num_heads=12,
        mlp_ratio=4.0,
    )
    assert flow_cfg.hidden_dim == 768
    assert flow_cfg.num_layers == 4
    assert flow_cfg.num_heads == 12

    dec = FlowActionDecoder(
        action_dim_flat=16 * 20,
        obs_dim=512,
        hidden_dim=flow_cfg.hidden_dim,
        time_embed_dim=flow_cfg.time_embed_dim,
        prediction=flow_cfg.prediction,
        chunk_size=16,
        action_dim=20,
        num_layers=flow_cfg.num_layers,
        num_heads=flow_cfg.num_heads,
        mlp_ratio=flow_cfg.mlp_ratio,
        dropout=flow_cfg.dropout,
    )
    flow_params = sum(p.numel() for p in dec.parameters())
    assert 25_000_000 <= flow_params <= 65_000_000, f"expected 25M-65M params, got {flow_params:,}"

    dit_cfg = NavikVLMConfig(dit_hidden_size=1024, dit_depth=12, dit_num_heads=16, emb_dim=512)
    dit = DiT(dit_cfg)
    dit_params = sum(p.numel() for p in dit.parameters())
    assert dit_params >= 200_000_000, f"expected >=200M DiT params, got {dit_params:,}"
