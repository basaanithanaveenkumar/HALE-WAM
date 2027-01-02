"""Tests for GraphModule execution, stack/loop weights, grads, and hook detachment."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.nodes.graph_module import GraphModule
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="_t2_gm_affine_block")
class _ToyAffineBlock(nn.Module):
    """Small linear block for testing GraphModule stack and loop semantics."""

    input_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    output_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)

    def __init__(self, dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def _two_node_spec() -> dict:
    return {
        "inputs": {"x": {"shape": ["B", 4], "dtype": "floating"}},
        "nodes": {
            "stacked": {
                "type": "_t2_gm_affine_block",
                "stack": 2,
                "dim": 4,
                "inputs": {"x": "x"},
            },
            "looped": {
                "type": "_t2_gm_affine_block",
                "loop": 2,
                "dim": 4,
                "inputs": {"x": "stacked.y"},
            },
        },
        "outputs": {
            "y": {"from": "looped.y", "shape": ["B", 4], "dtype": "floating"}
        },
    }


def test_graph_module_stack_loop_forward_grads_and_state_dict() -> None:
    """stack: 2 creates indexed distinct weights; loop: 2 shares unindexed weights."""
    torch.manual_seed(0)
    model = GraphModule(_two_node_spec(), level="model", node_path="m", attach_hooks=True)

    keys = set(model.state_dict().keys())
    assert "stacked.0.proj.weight" in keys
    assert "stacked.1.proj.weight" in keys
    assert "looped.proj.weight" in keys
    assert "looped.0.proj.weight" not in keys

    # Verify stacked layers have distinct weights
    assert not torch.equal(
        model.state_dict()["stacked.0.proj.weight"],
        model.state_dict()["stacked.1.proj.weight"],
    )

    x = torch.randn(2, 4, requires_grad=True)
    out = model(x=x)
    assert "y" in out
    assert out["y"].shape == (2, 4)

    # Verify mathematical equivalence: stacked[1](stacked[0](x)) -> looped(looped(.))
    with torch.no_grad():
        h = model.stacked[0](x)
        h = model.stacked[1](h)
        expected = model.looped(model.looped(h))
    assert torch.allclose(out["y"], expected, atol=1e-6)

    # Verify gradient flow through both stacked and looped parameters
    out["y"].sum().backward()
    assert x.grad is not None
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0


def test_graph_module_detach_port_hooks() -> None:
    """detach_port_hooks removes all attached forward hooks and is idempotent."""
    torch.manual_seed(1)
    model = GraphModule(_two_node_spec(), level="model", node_path="m", attach_hooks=True)
    removed = model.detach_port_hooks()
    assert removed > 0
    assert model.detach_port_hooks() == 0

    # Forward still works after detaching hooks
    out = model(x=torch.randn(2, 4))
    assert out["y"].shape == (2, 4)
