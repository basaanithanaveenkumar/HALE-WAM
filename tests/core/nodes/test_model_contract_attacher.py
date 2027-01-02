"""Unit tests for ModelContractAttacher recursive hook attachment and detachment."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.nodes.model_contract_attacher import ModelContractAttacher
from Navik_VLA.core.ports.port_spec import PortSpec


class _LeafContractModule(nn.Module):
    """Minimal leaf module with explicit PortSpec contracts."""

    input_ports = (PortSpec("x", ("B", "D"), "floating"),)
    output_ports = (PortSpec("y", ("B", "D"), "floating"),)

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ParentContractModule(nn.Module):
    """Small two-level module tree with contracts on both parent and child."""

    input_ports = (PortSpec("x", ("B", "D"), "floating"),)
    output_ports = (PortSpec("y", ("B", "D"), "floating"),)

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.leaf = _LeafContractModule(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.leaf(x)


class TestModelContractAttacher:
    """Tests for ModelContractAttacher.attach and detach."""

    def test_attach_does_not_alter_state_dict_outputs_or_gradients(self) -> None:
        torch.manual_seed(0)
        model = _ParentContractModule(dim=8)
        x = torch.randn(2, 8)

        keys_before = list(model.state_dict().keys())
        out_before = model(x)
        out_before.sum().backward()
        grads_before = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        model.zero_grad()

        handles = ModelContractAttacher.attach(model, node_path="parent")
        assert len(handles) > 0
        assert list(model.state_dict().keys()) == keys_before

        out_after = model(x)
        assert torch.equal(out_before, out_after)

        out_after.sum().backward()
        for name, param in model.named_parameters():
            assert param.grad is not None
            assert torch.equal(param.grad, grads_before[name])

        ModelContractAttacher.detach(model)

    def test_wrong_rank_raises_shape_mismatch_error(self) -> None:
        model = _ParentContractModule(dim=8)
        ModelContractAttacher.attach(model, node_path="parent")
        bad_rank = torch.randn(2, 4, 8)

        try:
            with pytest.raises(ShapeMismatchError):
                model(bad_rank)
        finally:
            ModelContractAttacher.detach(model)

    def test_wrong_dtype_raises_dtype_mismatch_error(self) -> None:
        model = _ParentContractModule(dim=8)
        ModelContractAttacher.attach(model, node_path="parent")
        bad_dtype = torch.ones(2, 8, dtype=torch.int64)

        try:
            with pytest.raises(DTypeMismatchError):
                model(bad_dtype)
        finally:
            ModelContractAttacher.detach(model)

    def test_detach_removes_hooks_and_returns_count(self) -> None:
        model = _ParentContractModule(dim=8)
        handles = ModelContractAttacher.attach(model, node_path="parent")
        expected_count = len(handles)
        assert expected_count > 0

        removed_first = ModelContractAttacher.detach(model)
        removed_second = ModelContractAttacher.detach(model)

        assert removed_first == expected_count
        assert removed_second == 0

    def test_attach_is_idempotent_across_child_submodules(self) -> None:
        parent = _ParentContractModule(dim=8)
        first = ModelContractAttacher.attach(parent, node_path="parent")
        assert len(first) > 0

        second = ModelContractAttacher.attach(parent, node_path="parent")
        assert second == []

        removed = ModelContractAttacher.detach(parent)
        assert removed == len(first)
        assert ModelContractAttacher.detach(parent) == 0
