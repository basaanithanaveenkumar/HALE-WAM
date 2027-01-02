"""Unit tests for MoeRouter, SwigluExpert, NimbusTransformerBlock, and NimbusTransformer."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS
from Navik_VLA.nn.blocks.nimbus_transformer import NimbusTransformer
from Navik_VLA.nn.blocks.nimbus_transformer_block import NimbusTransformerBlock
from Navik_VLA.nn.layers.moe_router import MoeRouter
from Navik_VLA.nn.layers.swiglu_expert import SwigluExpert


def test_nimbus_components_registered_in_expected_registries() -> None:
    """Req 1: MoeRouter and SwigluExpert register in LAYERS; block and transformer register in BLOCKS."""
    assert "moe_router" in LAYERS
    assert LAYERS.get("moe_router") is MoeRouter
    assert "moe_router" not in BLOCKS and "moe_router" not in MODELS

    assert "swiglu_expert" in LAYERS
    assert LAYERS.get("swiglu_expert") is SwigluExpert
    assert "swiglu_expert" not in BLOCKS and "swiglu_expert" not in MODELS

    assert "nimbus_transformer_block" in BLOCKS
    assert BLOCKS.get("nimbus_transformer_block") is NimbusTransformerBlock
    assert "nimbus_transformer_block" not in LAYERS and "nimbus_transformer_block" not in MODELS

    assert "nimbus_transformer" in BLOCKS
    assert BLOCKS.get("nimbus_transformer") is NimbusTransformer
    assert "nimbus_transformer" not in LAYERS and "nimbus_transformer" not in MODELS


def test_moe_router_and_swiglu_expert_smoke_grad_and_jvp() -> None:
    """Req 1: MoeRouter instantiates cleanly; SwigluExpert preserves shape, flows grads, and supports jvp."""
    torch.manual_seed(0)
    router = MoeRouter(model_dim=32, num_experts=4, top_k=2, capacity_factor=1.25)
    assert router is not None

    expert = SwigluExpert(model_dim=32, hidden_dim=64)
    tokens = torch.randn(2, 5, 32, requires_grad=True)
    out = expert(tokens)
    assert out.shape == (2, 5, 32)
    assert torch.isfinite(out).all()

    out.pow(2).sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert tokens.grad.abs().sum().item() > 0.0
    for name, param in expert.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"

    tangent = torch.randn(2, 5, 32)
    primal, jvp_out = torch.func.jvp(expert, (tokens.detach(),), (tangent,))
    assert primal.shape == (2, 5, 32)
    assert jvp_out.shape == (2, 5, 32)
    assert torch.isfinite(primal).all() and torch.isfinite(jvp_out).all()
    assert jvp_out.abs().sum().item() > 0.0


@pytest.mark.parametrize(
    ("num_loops", "truncate_backprop_loops"),
    [
        (0, 2),
        (-2, 2),
        (2, 0),
        (2, -1),
    ],
)
def test_nimbus_transformer_invalid_loop_args_raise_value_error(
    num_loops: int,
    truncate_backprop_loops: int | None,
) -> None:
    """Req 1: num_loops < 1 or truncate_backprop_loops < 1 must raise ValueError."""
    with pytest.raises(ValueError, match=r".+"):
        NimbusTransformer(
            input_dim=16,
            model_dim=32,
            num_loops=num_loops,
            num_heads=4,
            num_experts=4,
            top_k=2,
            expert_hidden=64,
            truncate_backprop_loops=truncate_backprop_loops,
        )


def test_nimbus_block_output_contract_and_default_modality() -> None:
    """Req 1: NimbusTransformerBlock returns {'output': (B,T,D), 'z_loss': (), 'balance_loss': ()}."""
    torch.manual_seed(1)
    block = NimbusTransformerBlock(
        model_dim=32,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=1e-4,
        num_modalities=3,
    )
    tokens = torch.randn(2, 6, 32)
    out = block(tokens, modality_ids=None)

    assert set(out.keys()) >= {"output", "z_loss", "balance_loss"}
    assert out["output"].shape == (2, 6, 32)
    assert out["z_loss"].ndim == 0
    assert out["balance_loss"].ndim == 0
    assert torch.isfinite(out["output"]).all()
    assert torch.isfinite(out["z_loss"])
    assert torch.isfinite(out["balance_loss"])


def test_nimbus_block_mot_modality_routing_changes_output() -> None:
    """Req 1: Changing modality_ids routes tokens through distinct per-modality Q/K/V/O, norms, and routers."""
    torch.manual_seed(2)
    block = NimbusTransformerBlock(
        model_dim=32,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
        num_modalities=3,
    )
    tokens = torch.randn(2, 6, 32)
    mod_a = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]], dtype=torch.long)
    mod_b = torch.tensor([[2, 2, 0, 0, 1, 1], [2, 2, 0, 0, 1, 1]], dtype=torch.long)

    out_a = block(tokens, modality_ids=mod_a)["output"]
    out_b = block(tokens, modality_ids=mod_b)["output"]

    assert torch.isfinite(out_a).all() and torch.isfinite(out_b).all()
    assert not torch.allclose(out_a, out_b)


def test_nimbus_block_joint_cross_modality_attention() -> None:
    """Req 1: Perturbing a vis token affects action and world tokens via joint cross-modality attention."""
    torch.manual_seed(3)
    block = NimbusTransformerBlock(
        model_dim=32,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
        num_modalities=3,
    )
    tokens = torch.randn(1, 6, 32)
    modality_ids = torch.tensor([[0, 0, 1, 1, 2, 2]], dtype=torch.long)

    perturbed = tokens.clone()
    perturbed[:, 5, :] += 10.0

    out_base = block(tokens, modality_ids=modality_ids)["output"]
    out_pert = block(perturbed, modality_ids=modality_ids)["output"]

    assert not torch.allclose(out_base[:, 0:2], out_pert[:, 0:2])
    assert not torch.allclose(out_base[:, 2:4], out_pert[:, 2:4])


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_nimbus_transformer_configurable_num_loops_and_loop_norms(num_loops: int) -> None:
    """Req 1: NimbusTransformer supports num_loops in (1, 2, 4) and emits detached 0-D loop_norms."""
    torch.manual_seed(4)
    model = NimbusTransformer(
        input_dim=16,
        model_dim=32,
        num_loops=num_loops,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
        truncate_backprop_loops=2,
        num_modalities=3,
    )
    tokens = torch.randn(2, 6, 16)
    modality_ids = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]], dtype=torch.long)

    out = model(tokens, modality_ids=modality_ids)
    assert set(out.keys()) >= {"output", "z_loss", "balance_loss", "loop_norms"}
    assert out["output"].shape == (2, 6, 16)
    assert out["z_loss"].ndim == 0 and torch.isfinite(out["z_loss"])
    assert out["balance_loss"].ndim == 0 and torch.isfinite(out["balance_loss"])
    assert torch.isfinite(out["output"]).all()

    loop_norms = out["loop_norms"]
    assert isinstance(loop_norms, list)
    assert len(loop_norms) == num_loops
    for norm in loop_norms:
        assert isinstance(norm, torch.Tensor)
        assert norm.ndim == 0
        assert not norm.requires_grad
        assert norm.device == tokens.device
        assert torch.isfinite(norm)


def test_nimbus_transformer_truncate_backprop_loops_gradient_flow() -> None:
    """Req 1: truncate_backprop_loops=2 flows finite non-zero grads from last 2 loops and differs from full BPTT."""
    torch.manual_seed(5)
    common_kwargs = dict(
        input_dim=16,
        model_dim=32,
        num_loops=4,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
        num_modalities=3,
    )
    trunc_model = NimbusTransformer(truncate_backprop_loops=2, **common_kwargs)
    full_model = NimbusTransformer(truncate_backprop_loops=None, **common_kwargs)
    full_model.load_state_dict(trunc_model.state_dict())

    tokens_trunc = torch.randn(2, 6, 16, requires_grad=True)
    tokens_full = tokens_trunc.detach().clone().requires_grad_(True)
    modality_ids = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2]], dtype=torch.long)

    out_trunc = trunc_model(tokens_trunc, modality_ids=modality_ids)
    loss_trunc = F.mse_loss(out_trunc["output"], torch.zeros_like(out_trunc["output"]))
    loss_trunc.backward()

    trunc_grads = {name: p.grad.detach().clone() for name, p in trunc_model.named_parameters() if p.grad is not None}
    assert trunc_grads, "Expected gradients on NimbusTransformer parameters"
    assert any(g.abs().sum().item() > 0.0 for g in trunc_grads.values())
    assert all(torch.isfinite(g).all() for g in trunc_grads.values())

    out_full = full_model(tokens_full, modality_ids=modality_ids)
    loss_full = F.mse_loss(out_full["output"], torch.zeros_like(out_full["output"]))
    loss_full.backward()

    full_grads = {name: p.grad.detach().clone() for name, p in full_model.named_parameters() if p.grad is not None}
    assert all(torch.isfinite(g).all() for g in full_grads.values())
    assert any(
        name in full_grads and not torch.allclose(trunc_grads[name], full_grads[name], atol=1e-7)
        for name in trunc_grads
    )


def test_nimbus_block_and_transformer_determinism() -> None:
    """Req 1: Repeated calls with identical weights and inputs are bitwise deterministic."""
    torch.manual_seed(6)
    block = NimbusTransformerBlock(
        model_dim=32,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
    )
    b_tokens = torch.randn(2, 6, 32)
    mod_ids = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 2, 0, 1, 2]], dtype=torch.long)
    b1 = block(b_tokens, modality_ids=mod_ids)
    b2 = block(b_tokens, modality_ids=mod_ids)
    assert torch.equal(b1["output"], b2["output"])
    assert torch.equal(b1["z_loss"], b2["z_loss"])
    assert torch.equal(b1["balance_loss"], b2["balance_loss"])

    model = NimbusTransformer(
        input_dim=16,
        model_dim=32,
        num_loops=3,
        num_heads=4,
        num_experts=4,
        top_k=2,
        expert_hidden=64,
        gate_init=0.1,
        truncate_backprop_loops=2,
    )
    m_tokens = torch.randn(2, 6, 16)
    m1 = model(m_tokens, modality_ids=mod_ids)
    m2 = model(m_tokens, modality_ids=mod_ids)
    assert torch.equal(m1["output"], m2["output"])
    assert torch.equal(m1["z_loss"], m2["z_loss"])
    assert torch.equal(m1["balance_loss"], m2["balance_loss"])
    for n1, n2 in zip(m1["loop_norms"], m2["loop_norms"], strict=True):
        assert torch.equal(n1, n2)
