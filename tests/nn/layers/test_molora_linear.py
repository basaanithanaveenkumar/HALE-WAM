"""Stub-only unit tests for MoLoRALinear."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from Navik_VLA.core.registry import LAYERS
from Navik_VLA.nn.layers.molora_linear import MoLoRALinear


def test_molora_linear_registered_in_layers() -> None:
    """MoLoRALinear is registered in LAYERS under 'molora_linear'."""
    assert "molora_linear" in LAYERS
    assert LAYERS.get("molora_linear") is MoLoRALinear


def test_init_freezes_base_and_shapes() -> None:
    """Base weights are frozen; lora_a, lora_b, and router have expected shapes."""
    base = nn.Linear(16, 12, bias=True)
    layer = MoLoRALinear(base, num_experts=4, r=6, top_k=2, alpha=12)

    assert base.weight.requires_grad is False
    assert base.bias is not None and base.bias.requires_grad is False
    assert layer.lora_a.shape == (4, 6, 16)
    assert layer.lora_b.shape == (4, 12, 6)
    assert torch.all(layer.lora_b == 0)
    assert isinstance(layer.router, nn.Linear)
    assert layer.router.in_features == 16
    assert layer.router.out_features == 4
    assert layer.router.bias is None


def test_rank_clamped_to_min_dim() -> None:
    """Rank is clamped to max(1, min(r, min(d_in, d_out)))."""
    base = nn.Linear(4, 6)
    layer = MoLoRALinear(base, num_experts=3, r=16, top_k=1, alpha=8)

    assert layer.lora_a.shape == (3, 4, 4)
    assert layer.lora_b.shape == (3, 6, 4)


@pytest.mark.parametrize("routing", ["top_k", "soft"])
@pytest.mark.parametrize("shape", [(5, 16), (2, 7, 16)])
def test_zero_init_matches_base_exactly(routing: str, shape: tuple[int, ...]) -> None:
    """Zero-initialized lora_b produces output matching base(x) within atol=1e-6."""
    torch.manual_seed(0)
    base = nn.Linear(16, 10)
    layer = MoLoRALinear(base, num_experts=4, r=4, top_k=2, alpha=8, routing=routing)
    x = torch.randn(*shape)

    out = layer(x)
    ref = base(x)

    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-6)


@pytest.mark.parametrize("routing,top_k", [("top_k", 1), ("top_k", 2), ("top_k", 4), ("soft", 2)])
def test_nonzero_lora_b_modifies_output_and_records_aux(routing: str, top_k: int) -> None:
    """Non-zero lora_b changes output and populates balance/z losses and expert usage."""
    torch.manual_seed(1)
    base = nn.Linear(12, 8)
    layer = MoLoRALinear(base, num_experts=4, r=4, top_k=top_k, alpha=8, routing=routing)
    with torch.no_grad():
        layer.lora_b.normal_(std=0.1)

    x = torch.randn(3, 5, 12)
    out = layer(x)

    assert out.shape == (3, 5, 8)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out, base(x), atol=1e-5)

    assert layer.last_balance_loss is not None
    assert layer.last_balance_loss.ndim == 0
    assert torch.isfinite(layer.last_balance_loss)
    assert layer.last_balance_loss.requires_grad is True

    assert layer.last_z_loss is not None
    assert layer.last_z_loss.ndim == 0
    assert torch.isfinite(layer.last_z_loss)
    assert layer.last_z_loss.requires_grad is True

    assert layer.last_expert_usage is not None
    assert layer.last_expert_usage.requires_grad is False
    assert layer.last_expert_usage.shape == (4,)
    assert (layer.last_expert_usage >= 0).all()
    assert torch.isclose(layer.last_expert_usage.sum(), torch.tensor(1.0), atol=1e-5)


def test_router_temperature_changes_output() -> None:
    """Different router_temp values scale router logits and change output."""
    torch.manual_seed(2)
    base = nn.Linear(10, 6)
    layer_sharp = MoLoRALinear(base, num_experts=4, r=4, top_k=2, routing="soft", router_temp=0.1)
    layer_flat = MoLoRALinear(base, num_experts=4, r=4, top_k=2, routing="soft", router_temp=10.0)
    layer_flat.load_state_dict(layer_sharp.state_dict())
    with torch.no_grad():
        layer_sharp.lora_b.normal_(std=0.2)
        layer_flat.lora_b.copy_(layer_sharp.lora_b)

    x = torch.randn(4, 10)
    out_sharp = layer_sharp(x)
    out_flat = layer_flat(x)

    assert not torch.allclose(out_sharp, out_flat, atol=1e-5)


def test_router_noise_only_in_training_mode() -> None:
    """router_noise adds stochasticity in train() mode but eval() is deterministic."""
    torch.manual_seed(3)
    base = nn.Linear(10, 6)
    layer = MoLoRALinear(base, num_experts=4, r=4, top_k=2, routing="soft", router_noise=0.5)
    with torch.no_grad():
        layer.lora_b.normal_(std=0.2)

    x = torch.randn(4, 10)

    layer.eval()
    eval_1 = layer(x)
    eval_2 = layer(x)
    assert torch.equal(eval_1, eval_2)

    layer.train()
    train_1 = layer(x)
    train_2 = layer(x)
    assert not torch.allclose(train_1, train_2, atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_experts": 0},
        {"num_experts": -1},
        {"r": 0},
        {"r": -2},
        {"alpha": 0},
        {"alpha": -1.0},
        {"routing": "dense"},
        {"routing": ""},
        {"top_k": 0},
        {"top_k": 5, "num_experts": 4},
        {"router_temp": 0.0},
        {"router_temp": -0.5},
        {"router_noise": -0.1},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"dropout": 1.5},
    ],
)
def test_invalid_args_raise_value_error(kwargs: dict) -> None:
    """Invalid hyperparameters raise ValueError."""
    base = nn.Linear(8, 8)
    with pytest.raises(ValueError):
        MoLoRALinear(base, **kwargs)


@pytest.mark.parametrize("routing", ["top_k", "soft"])
def test_gradients_flow_to_adapters_and_router_only(routing: str) -> None:
    """Gradients flow to lora_a, lora_b, and router.weight; base stays frozen."""
    torch.manual_seed(4)
    base = nn.Linear(12, 8, bias=True)
    layer = MoLoRALinear(base, num_experts=4, r=4, top_k=2, alpha=8, routing=routing)
    with torch.no_grad():
        layer.lora_b.normal_(std=0.1)

    x = torch.randn(3, 4, 12)
    out = layer(x)
    loss = out.pow(2).mean() + 0.01 * layer.last_balance_loss + 0.001 * layer.last_z_loss
    loss.backward()

    assert layer.lora_a.grad is not None and torch.isfinite(layer.lora_a.grad).all()
    assert layer.lora_b.grad is not None and torch.isfinite(layer.lora_b.grad).all()
    assert layer.router.weight.grad is not None and torch.isfinite(layer.router.weight.grad).all()
    assert base.weight.grad is None
    assert base.bias is not None and base.bias.grad is None


def test_fixed_seed_determinism() -> None:
    """Identical seeds yield identical initialization and forward outputs."""
    x = torch.randn(3, 12)

    torch.manual_seed(42)
    layer_a = MoLoRALinear(nn.Linear(12, 8), num_experts=4, r=4, top_k=2)
    with torch.no_grad():
        layer_a.lora_b.normal_(std=0.1)
    out_a = layer_a(x)

    torch.manual_seed(42)
    layer_b = MoLoRALinear(nn.Linear(12, 8), num_experts=4, r=4, top_k=2)
    with torch.no_grad():
        layer_b.lora_b.normal_(std=0.1)
    out_b = layer_b(x)

    assert torch.equal(out_a, out_b)


def test_checkpoint_state_dict_round_trip() -> None:
    """state_dict / load_state_dict round-trip reproduces exact outputs."""
    torch.manual_seed(7)
    src = MoLoRALinear(nn.Linear(12, 8), num_experts=4, r=4, top_k=2, routing="top_k")
    with torch.no_grad():
        src.lora_b.normal_(std=0.1)
    src.eval()

    dst = MoLoRALinear(nn.Linear(12, 8), num_experts=4, r=4, top_k=2, routing="top_k")
    dst.load_state_dict(src.state_dict())
    dst.eval()

    x = torch.randn(4, 12)
    assert torch.equal(src(x), dst(x))
