"""Behaviour tests for the existing DecoderTransformer and PortValidator hooks."""

from __future__ import annotations

import copy

import pytest
import torch

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator
from Navik_VLA.nn.layers.positional.rotary_positional_encoding import (
    RotaryPositionalEncoding,
)
from Navik_VLA.nn.models.backbones.decoder_transformer import DecoderTransformer


def _make_dense_decoder(
    num_layers: int = 2,
    emb_dim: int = 16,
    num_heads: int = 2,
    mlp_dim: int = 32,
) -> DecoderTransformer:
    """Build a small deterministic dense DecoderTransformer for CPU tests."""
    torch.manual_seed(0)
    return DecoderTransformer(
        num_layers=num_layers,
        emb_dim=emb_dim,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        drop_fact=0.0,
        use_moe=False,
    )


def _make_moe_decoder(
    num_layers: int = 2,
    emb_dim: int = 16,
    num_heads: int = 2,
) -> DecoderTransformer:
    """Build a small deterministic MoE DecoderTransformer for CPU tests."""
    torch.manual_seed(0)
    return DecoderTransformer(
        num_layers=num_layers,
        emb_dim=emb_dim,
        num_heads=num_heads,
        drop_fact=0.0,
        use_moe=True,
        moe_hid_scale=1.0,
        moe_num_routed_experts=4,
        moe_top_k=2,
        moe_num_shared_experts=1,
    )


@pytest.mark.parametrize("use_moe", [False, True])
def test_decoder_transformer_shape_determinism_and_gradients(use_moe: bool) -> None:
    """Dense and MoE DecoderTransformer produce [B, S, D], are deterministic, and have finite grads."""
    batch_size, seq_len, emb_dim = 2, 5, 16
    model = _make_moe_decoder() if use_moe else _make_dense_decoder()
    model.eval()

    torch.manual_seed(42)
    x = torch.randn(batch_size, seq_len, emb_dim, requires_grad=True)
    y1 = model(x)
    assert y1.shape == (batch_size, seq_len, emb_dim)
    assert torch.isfinite(y1).all()

    torch.manual_seed(42)
    x_clone = x.detach().clone()
    y2 = model(x_clone)
    assert torch.equal(y1, y2)

    loss = y1.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


@pytest.mark.parametrize("use_moe", [False, True])
def test_decoder_transformer_causal_masking(use_moe: bool) -> None:
    """Perturbing token t+1 must not affect the output at token t."""
    batch_size, seq_len, emb_dim = 2, 6, 16
    model = _make_moe_decoder() if use_moe else _make_dense_decoder()
    model.eval()

    torch.manual_seed(7)
    x1 = torch.randn(batch_size, seq_len, emb_dim)
    x2 = x1.clone()
    x2[:, 3:, :] = x2[:, 3:, :] + 5.0

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    assert torch.allclose(y1[:, :3, :], y2[:, :3, :], atol=1e-6)


@pytest.mark.parametrize("use_moe", [False, True])
def test_decoder_transformer_pad_mask_and_rope(use_moe: bool) -> None:
    """DecoderTransformer supports pad_mask and RotaryPositionalEncoding."""
    batch_size, seq_len, emb_dim, num_heads = 2, 5, 16, 2
    model = _make_moe_decoder() if use_moe else _make_dense_decoder()
    model.eval()

    torch.manual_seed(11)
    x = torch.randn(batch_size, seq_len, emb_dim)
    pad_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    rope = RotaryPositionalEncoding(emb_dim // num_heads)

    with torch.no_grad():
        y = model(x, pad_mask=pad_mask, positional=rope)

    assert y.shape == (batch_size, seq_len, emb_dim)
    assert torch.isfinite(y).all()


def test_decoder_transformer_preserved_state_dict_keys() -> None:
    """state_dict keys match Section 9 name map: layers.{i}.{attn,norm1,ffn,norm2}.* and norm.{weight,bias}."""
    num_layers = 2
    model = _make_dense_decoder(num_layers=num_layers)
    keys = set(model.state_dict().keys())

    assert "norm.weight" in keys
    assert "norm.bias" in keys

    for i in range(num_layers):
        for sub in ("attn", "norm1", "ffn", "norm2"):
            prefix = f"layers.{i}.{sub}."
            assert any(k.startswith(prefix) for k in keys), (
                f"Missing state_dict keys with prefix {prefix!r}"
            )


def test_port_validator_hooks_non_interference() -> None:
    """PortValidator.attach_hooks produces bit-for-bit identical outputs, grads, and state_dict keys."""
    batch_size, seq_len, emb_dim = 2, 4, 16
    base_model = _make_dense_decoder()
    hooked_model = copy.deepcopy(base_model)

    in_ports = (PortSpec(name="inputs", shape=("B", "S", emb_dim), dtype="floating"),)
    out_ports = (PortSpec(name="hidden", shape=("B", "S", emb_dim), dtype="floating"),)
    handles = PortValidator.attach_hooks(
        hooked_model,
        input_ports=in_ports,
        output_ports=out_ports,
        node_path="decoder_transformer",
    )

    try:
        assert list(base_model.state_dict().keys()) == list(hooked_model.state_dict().keys())

        torch.manual_seed(123)
        x_base = torch.randn(batch_size, seq_len, emb_dim, requires_grad=True)
        x_hook = x_base.detach().clone().requires_grad_(True)

        y_base = base_model(x_base)
        y_hook = hooked_model(x_hook)
        assert torch.equal(y_base, y_hook)

        y_base.sum().backward()
        y_hook.sum().backward()

        assert x_base.grad is not None and x_hook.grad is not None
        assert torch.equal(x_base.grad, x_hook.grad)
        for (n1, p1), (n2, p2) in zip(
            base_model.named_parameters(), hooked_model.named_parameters(), strict=True
        ):
            assert n1 == n2
            assert p1.grad is not None and p2.grad is not None
            assert torch.equal(p1.grad, p2.grad)
    finally:
        for handle in handles:
            handle.remove()
