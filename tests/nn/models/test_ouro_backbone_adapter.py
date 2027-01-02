"""Unit tests for OuroBackboneAdapter."""

from __future__ import annotations

import pytest
import torch

from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.nodes.model_contract_attacher import ModelContractAttacher
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.models.ouro_backbone_adapter import OuroBackboneAdapter


class TestOuroBackboneAdapter:
    """Contract, CPU execution, determinism, and checkpoint tests for OuroBackboneAdapter."""

    def test_registration_and_ports(self) -> None:
        assert "ouro_backbone" in MODELS
        assert MODELS.get("ouro_backbone") is OuroBackboneAdapter

        input_names = [spec.name for spec in OuroBackboneAdapter.input_ports]
        output_names = [spec.name for spec in OuroBackboneAdapter.output_ports]
        assert input_names == ["inputs", "pad_mask"]
        assert OuroBackboneAdapter.input_ports[1].optional is True
        assert output_names == ["tokens"]

    def test_default_kwargs_cpu_forward_determinism_and_gradients(self) -> None:
        torch.manual_seed(0)
        model = OuroBackboneAdapter()
        x = torch.randn(2, 6, 32, requires_grad=True)

        model.eval()
        out1 = model(x)
        out2 = model(x)

        assert out1.shape == (2, 6, 32)
        assert torch.isfinite(out1).all()
        assert torch.equal(out1, out2)

        model.train()
        out = model(x)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

    def test_loop_config_path_cpu_forward(self) -> None:
        torch.manual_seed(1)
        model = OuroBackboneAdapter(loop_config_path="configs/models/ouro_looped.yaml")
        x = torch.randn(2, 6, 32, requires_grad=True)
        pad_mask = torch.zeros(2, 6, dtype=torch.bool)

        model.eval()
        out = model(x, pad_mask=pad_mask)
        assert out.shape == (2, 6, 32)
        assert torch.isfinite(out).all()

        model.train()
        out_train = model(x, pad_mask=pad_mask)
        out_train.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_state_dict_round_trip_exact(self) -> None:
        torch.manual_seed(2)
        model_a = OuroBackboneAdapter()
        model_b = OuroBackboneAdapter()
        model_b.load_state_dict(model_a.state_dict())

        model_a.eval()
        model_b.eval()
        x = torch.randn(2, 5, 32)
        out_a = model_a(x)
        out_b = model_b(x)

        max_diff = (out_a - out_b).abs().max().item()
        assert max_diff == 0.0

    def test_contract_attacher_enforces_dtype_and_rank(self) -> None:
        model = OuroBackboneAdapter()
        ModelContractAttacher.attach(model, node_path="ouro_backbone")

        try:
            with pytest.raises(DTypeMismatchError):
                model(torch.ones(2, 6, 32, dtype=torch.int64))
            with pytest.raises(ShapeMismatchError):
                model(torch.randn(2, 32))
        finally:
            ModelContractAttacher.detach(model)
