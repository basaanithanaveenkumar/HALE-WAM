"""Blocks, backbones, embeddings and heads keep their documented shapes and checkpoint keys."""

from __future__ import annotations

import pytest
import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.exceptions import ModelInputError
from Halo_VLA.nn.backbones import DecoderTransformer, DiT, VisTransformer
from Halo_VLA.nn.blocks import TransformerBlock
from Halo_VLA.nn.heads import FlowActionDecoder
from Halo_VLA.nn.positional import ScalarTimestepEmbedder, SinusoidalPositionalEmbedding


def test_dense_block_keeps_its_checkpoint_keys() -> None:
    keys = set(TransformerBlock(8, 2, mlp_dim=16, use_moe=False).state_dict())
    assert {"ffn.0.weight", "ffn.2.weight", "attn.heads.0.query_proj.weight", "norm1.weight"} <= keys


@pytest.mark.parametrize("router", ["best_k", "noisy_best_k"])
def test_decoder_uses_the_configured_router(router: str) -> None:
    decoder = DecoderTransformer(1, 8, 2, 16, moe_num_routed_experts=3, moe_top_k=1, moe_router=router)
    assert decoder(torch.randn(2, 4, 8)).shape == (2, 4, 8)


def test_gradient_checkpointing_gives_the_same_gradients() -> None:
    torch.manual_seed(0)
    decoder = DecoderTransformer(2, 8, 2, 16, use_moe=False)
    x = torch.randn(2, 4, 8)

    def gradients(checkpointing: bool) -> list[torch.Tensor]:
        decoder.gradient_checkpointing = checkpointing
        decoder.zero_grad()
        decoder(x).square().mean().backward()
        return [p.grad.clone() for p in decoder.parameters()]

    for plain, recomputed in zip(gradients(False), gradients(True), strict=True):
        torch.testing.assert_close(plain, recomputed)


def test_vision_transformer_makes_one_token_per_patch() -> None:
    encoder = VisTransformer(img_size=32, p_size=16, emb_dim=8, num_layers=1, num_heads=2, mlp_dim=16)
    assert encoder(torch.randn(2, 3, 32, 32)).shape == (2, 4, 8)


@pytest.mark.parametrize("side", [16, 32])
def test_dit_returns_an_image_at_any_supported_resolution(side: int) -> None:
    config = HaloVLMConfig(emb_dim=8, dit_hidden_size=16, dit_depth=1, dit_num_heads=2, dit_max_resolution=32,
                           dit_patch_size=8)
    out = DiT(config)(torch.randn(2, config.dit_in_channels, side, side), torch.rand(2), torch.randn(2, 8))
    assert out.shape == (2, config.dit_out_channels, side, side)


def test_odd_timestep_width_is_padded() -> None:
    assert ScalarTimestepEmbedder.sinusoidal_features(torch.rand(3), 7).shape == (3, 7)


def test_position_table_rejects_long_sequences() -> None:
    with pytest.raises(ModelInputError):
        SinusoidalPositionalEmbedding(8, max_len=4)(torch.zeros(1, 5, 8))


def test_flow_decoder_predicts_one_velocity_per_action_value() -> None:
    decoder = FlowActionDecoder(action_dim_flat=6, obs_dim=8, hidden_dim=16, time_embed_dim=8)
    assert decoder(torch.randn(2, 6), torch.rand(2), torch.randn(2, 8)).shape == (2, 6)
