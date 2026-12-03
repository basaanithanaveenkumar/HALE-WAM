"""Attention layers: shapes, masking and agreement between the fused and the explicit forms."""

from __future__ import annotations

import pytest
import torch

from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.nn.attention import GatedCrossAttentionBlock, HeadAttn, MultiHeadAttn, SelfAttn


def test_fused_attention_matches_the_per_head_reference() -> None:
    torch.manual_seed(0)
    attention = MultiHeadAttn(emb_dim=16, num_heads=4, causal_mask=True).eval()
    x = torch.randn(2, 5, 16)
    pad = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    for head in attention.heads:
        head.causal_mask = True  # the explicit single-head path must apply the same masks
    reference = attention.proj(torch.cat([head(x, pad) for head in attention.heads], dim=-1))
    torch.testing.assert_close(attention(x, pad), reference)


def test_causal_attention_ignores_the_future() -> None:
    attention = MultiHeadAttn(emb_dim=8, num_heads=2, causal_mask=True).eval()
    x = torch.randn(1, 4, 8)
    changed = x.clone()
    changed[:, 3] += 10.0
    torch.testing.assert_close(attention(x)[:, :3], attention(changed)[:, :3])


def test_head_count_must_divide_the_width() -> None:
    with pytest.raises(HaloVLAConfigError):
        MultiHeadAttn(emb_dim=10, num_heads=4)


@pytest.mark.parametrize("module", [HeadAttn(8, head_size=4, return_attn_weights=True), SelfAttn(8, True)])
def test_attention_weights_are_a_distribution_over_unpadded_keys(module) -> None:
    pad = torch.tensor([[1, 1, 0]])
    _, weights = module(torch.randn(1, 3, 8), pad_mask=pad)
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 3))
    assert torch.all(weights[..., 2] == 0)


def test_closed_gates_make_the_gated_block_an_identity() -> None:
    block = GatedCrossAttentionBlock(dim=8, kv_dim=6, num_heads=2, ffn_mult=2, dropout=0.0, gate_init=0.0)
    x = torch.randn(2, 3, 8)
    torch.testing.assert_close(block(x, torch.randn(2, 4, 6)), x)
