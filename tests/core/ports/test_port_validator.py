"""Tests for PortValidator static checks, output mapping, and forward hooks."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.errors import (
    DTypeMismatchError,
    MissingInputError,
    OutputContractError,
    ShapeMismatchError,
)
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator


class _TinyLinear(nn.Module):
    """Minimal module for testing non-invasive forward hooks."""

    def __init__(self, in_dim: int = 4, out_dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


def test_dtype_family_mapping() -> None:
    """dtype_family maps PyTorch dtypes to floating, int64, and bool."""
    assert PortValidator.dtype_family(torch.float32) == "floating"
    assert PortValidator.dtype_family(torch.bfloat16) == "floating"
    assert PortValidator.dtype_family(torch.float16) == "floating"
    assert PortValidator.dtype_family(torch.int64) == "int64"
    assert PortValidator.dtype_family(torch.bool) == "bool"


def test_check_tensor_passes_fp32_bf16_and_ellipsis() -> None:
    """check_tensor accepts fp32/bf16 for floating and leading '...' dims."""
    spec = PortSpec(name="x", shape=("B", "T", 4), dtype="floating")
    bindings: dict[str, int] = {}
    PortValidator.check_tensor(
        torch.zeros(2, 3, 4, dtype=torch.float32),
        spec,
        bindings,
        node_path="model.enc",
    )
    assert bindings == {"B": 2, "T": 3}

    # bf16 with matching bindings also passes
    PortValidator.check_tensor(
        torch.zeros(2, 3, 4, dtype=torch.bfloat16),
        spec,
        bindings,
        node_path="model.enc",
    )

    # Leading ellipsis matches arbitrary prefix dimensions
    ell_spec = PortSpec(name="y", shape=("...", 4), dtype="floating")
    PortValidator.check_tensor(
        torch.zeros(2, 3, 5, 4, dtype=torch.float32),
        ell_spec,
        {},
        node_path="model.enc",
    )


def test_check_tensor_shape_and_dtype_errors() -> None:
    """check_tensor raises ShapeMismatchError and DTypeMismatchError on violations."""
    spec = PortSpec(name="x", shape=("B", 4), dtype="floating")

    with pytest.raises(ShapeMismatchError):
        PortValidator.check_tensor(
            torch.zeros(2, 5, dtype=torch.float32),
            spec,
            {},
            node_path="model.enc",
        )

    with pytest.raises(ShapeMismatchError):
        PortValidator.check_tensor(
            torch.zeros(2, 3, 4, dtype=torch.float32),
            spec,
            {},
            node_path="model.enc",
        )

    with pytest.raises(ShapeMismatchError):
        PortValidator.check_tensor(
            torch.zeros(3, 4, dtype=torch.float32),
            spec,
            {"B": 2},
            node_path="model.enc",
        )

    with pytest.raises(DTypeMismatchError):
        PortValidator.check_tensor(
            torch.zeros(2, 4, dtype=torch.int64),
            spec,
            {},
            node_path="model.enc",
        )


def test_map_outputs_single_dict_tuple_and_errors() -> None:
    """map_outputs handles tensor, dict, tuple, and rejects bad keys/arity."""
    p_a = PortSpec(name="a", shape=("B", 4), dtype="floating")
    p_b = PortSpec(name="b", shape=("B", 4), dtype="floating")
    t1 = torch.zeros(2, 4)
    t2 = torch.ones(2, 4)

    assert PortValidator.map_outputs(t1, (p_a,), "n") == {"a": t1}
    assert PortValidator.map_outputs({"a": t1, "b": t2}, (p_a, p_b), "n") == {
        "a": t1,
        "b": t2,
    }
    assert PortValidator.map_outputs((t1, t2), (p_a, p_b), "n") == {
        "a": t1,
        "b": t2,
    }

    with pytest.raises(OutputContractError):
        PortValidator.map_outputs({"wrong": t1}, (p_a,), "n")

    with pytest.raises(OutputContractError):
        PortValidator.map_outputs((t1,), (p_a, p_b), "n")


def test_attach_hooks_non_invasive_and_missing_input() -> None:
    """attach_hooks preserves outputs, grads, and state_dict, and catches missing inputs."""
    torch.manual_seed(0)
    mod_ref = _TinyLinear(4, 4)
    mod_hooked = _TinyLinear(4, 4)
    mod_hooked.load_state_dict(mod_ref.state_dict())

    in_ports = (PortSpec(name="x", shape=("B", 4), dtype="floating"),)
    out_ports = (PortSpec(name="y", shape=("B", 4), dtype="floating"),)
    handles = PortValidator.attach_hooks(
        mod_hooked, in_ports, out_ports, node_path="model.lin"
    )
    assert len(handles) > 0
    assert list(mod_hooked.state_dict().keys()) == list(mod_ref.state_dict().keys())

    x_ref = torch.randn(2, 4, requires_grad=True)
    x_hooked = x_ref.detach().clone().requires_grad_(True)

    y_ref = mod_ref(x_ref)
    y_hooked = mod_hooked(x_hooked)
    assert torch.allclose(y_hooked, y_ref)

    y_ref.sum().backward()
    y_hooked.sum().backward()
    assert torch.allclose(x_hooked.grad, x_ref.grad)
    assert torch.allclose(mod_hooked.proj.weight.grad, mod_ref.proj.weight.grad)

    with pytest.raises(MissingInputError):
        mod_hooked()  # type: ignore[call-arg]

    for h in handles:
        h.remove()
