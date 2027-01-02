"""Unit tests for Section 9.3 input-injection and normalization layers."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from Navik_VLA.core.registry import LAYERS
from Navik_VLA.nn.layers.injection.concat_projection import ConcatProjection
from Navik_VLA.nn.layers.injection.gated_interpolation import GatedInterpolation
from Navik_VLA.nn.layers.injection.normalized_add import NormalizedAdd
from Navik_VLA.nn.layers.normalization.l2_norm_layer import L2NormLayer
from Navik_VLA.nn.layers.normalization.layer_norm_layer import LayerNormLayer


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _port_names(ports: tuple) -> tuple[str, ...]:
    return tuple(port.name for port in ports)


class TestConcatProjection:
    """Tests for ConcatProjection (LAYERS['concat_projection'])."""

    def test_registry_and_ports(self) -> None:
        assert "concat_projection" in LAYERS
        assert LAYERS.get("concat_projection") is ConcatProjection
        assert _port_names(ConcatProjection.input_ports) == ("state", "input")
        assert _port_names(ConcatProjection.output_ports) == ("tokens",)

    @pytest.mark.parametrize("bias", [False, True])
    def test_output_shape_and_param_count(self, bias: bool) -> None:
        torch.manual_seed(0)
        batch, seq_len, dim = 2, 5, 16
        layer = ConcatProjection(model_dim=dim, bias=bias)
        expected_params = 2 * dim * dim + (dim if bias else 0)
        assert _count_params(layer) == expected_params

        state = torch.randn(batch, seq_len, dim)
        injected = torch.randn(batch, seq_len, dim)
        out = layer(state, injected)
        assert out.shape == (batch, seq_len, dim)

    def test_shape_mismatch_raises(self) -> None:
        layer = ConcatProjection(model_dim=8)
        state = torch.randn(2, 4, 8)
        bad_input = torch.randn(2, 5, 8)
        with pytest.raises(Exception) as exc_info:
            layer(state, bad_input)
        assert type(exc_info.value).__name__ in {"ShapeMismatchError", "ValueError"}

    def test_determinism_and_gradients(self) -> None:
        torch.manual_seed(42)
        layer_a = ConcatProjection(model_dim=12, bias=True)
        state_a = torch.randn(2, 4, 12, requires_grad=True)
        inp_a = torch.randn(2, 4, 12, requires_grad=True)
        out_a = layer_a(state_a, inp_a)

        torch.manual_seed(42)
        layer_b = ConcatProjection(model_dim=12, bias=True)
        state_b = torch.randn(2, 4, 12)
        inp_b = torch.randn(2, 4, 12)
        out_b = layer_b(state_b, inp_b)

        assert torch.allclose(out_a, out_b)

        out_a.sum().backward()
        assert state_a.grad is not None and torch.isfinite(state_a.grad).all()
        assert inp_a.grad is not None and torch.isfinite(inp_a.grad).all()


class TestNormalizedAdd:
    """Tests for NormalizedAdd (LAYERS['normalized_add'])."""

    def test_registry_ports_and_zero_params(self) -> None:
        assert "normalized_add" in LAYERS
        assert LAYERS.get("normalized_add") is NormalizedAdd
        assert _port_names(NormalizedAdd.input_ports) == ("state", "input")
        assert _port_names(NormalizedAdd.output_ports) == ("tokens",)
        layer = NormalizedAdd()
        assert _count_params(layer) == 0

    @pytest.mark.parametrize("scale", [1.0, 2.5])
    def test_output_shape_and_l2_norm(self, scale: float) -> None:
        torch.manual_seed(7)
        batch, seq_len, dim = 2, 6, 16
        layer = NormalizedAdd(scale=scale)
        state = torch.randn(batch, seq_len, dim)
        injected = torch.randn(batch, seq_len, dim)
        out = layer(state, injected)
        assert out.shape == (batch, seq_len, dim)

        norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
        assert torch.allclose(norms, torch.full_like(norms, scale), atol=1e-5)

    def test_shape_mismatch_raises(self) -> None:
        layer = NormalizedAdd()
        state = torch.randn(2, 4, 8)
        bad_input = torch.randn(2, 4, 10)
        with pytest.raises(Exception) as exc_info:
            layer(state, bad_input)
        assert type(exc_info.value).__name__ in {"ShapeMismatchError", "ValueError"}

    def test_determinism(self) -> None:
        torch.manual_seed(11)
        state = torch.randn(2, 5, 8)
        injected = torch.randn(2, 5, 8)
        layer = NormalizedAdd(scale=1.5)
        out1 = layer(state, injected)
        out2 = layer(state, injected)
        assert torch.equal(out1, out2)


class TestGatedInterpolation:
    """Tests for GatedInterpolation (LAYERS['gated_interpolation'])."""

    def test_registry_and_ports(self) -> None:
        assert "gated_interpolation" in LAYERS
        assert LAYERS.get("gated_interpolation") is GatedInterpolation
        assert _port_names(GatedInterpolation.input_ports) == ("state", "input")
        assert _port_names(GatedInterpolation.output_ports) == ("tokens",)

    @pytest.mark.parametrize("bias", [False, True])
    def test_output_shape_and_param_count(self, bias: bool) -> None:
        torch.manual_seed(3)
        batch, seq_len, dim = 2, 5, 16
        layer = GatedInterpolation(model_dim=dim, bias=bias)
        expected_params = 2 * dim * dim + (dim if bias else 0)
        assert _count_params(layer) == expected_params

        state = torch.randn(batch, seq_len, dim)
        injected = torch.randn(batch, seq_len, dim)
        out = layer(state, injected)
        assert out.shape == (batch, seq_len, dim)

    def test_gate_bounds_and_extremes(self) -> None:
        torch.manual_seed(5)
        batch, seq_len, dim = 2, 4, 10
        layer = GatedInterpolation(model_dim=dim, bias=True)
        state = torch.randn(batch, seq_len, dim)
        injected = torch.randn(batch, seq_len, dim)

        gate = layer.compute_gate(state, injected)
        assert gate.shape == (batch, seq_len, dim)
        assert (gate >= 0.0).all() and (gate <= 1.0).all()

        with torch.no_grad():
            for name, param in layer.named_parameters():
                if "weight" in name or param.ndim >= 2:
                    param.zero_()
                elif "bias" in name:
                    param.fill_(50.0)
        out_state = layer(state, injected)
        assert torch.allclose(out_state, state, atol=1e-5)

        with torch.no_grad():
            for name, param in layer.named_parameters():
                if "weight" in name or param.ndim >= 2:
                    param.zero_()
                elif "bias" in name:
                    param.fill_(-50.0)
        out_input = layer(state, injected)
        assert torch.allclose(out_input, injected, atol=1e-5)

    def test_determinism_and_gradients(self) -> None:
        torch.manual_seed(99)
        layer_a = GatedInterpolation(model_dim=8, bias=True)
        state_a = torch.randn(2, 3, 8, requires_grad=True)
        inp_a = torch.randn(2, 3, 8, requires_grad=True)
        out_a = layer_a(state_a, inp_a)

        torch.manual_seed(99)
        layer_b = GatedInterpolation(model_dim=8, bias=True)
        state_b = torch.randn(2, 3, 8)
        inp_b = torch.randn(2, 3, 8)
        out_b = layer_b(state_b, inp_b)

        assert torch.allclose(out_a, out_b)

        out_a.sum().backward()
        assert state_a.grad is not None and torch.isfinite(state_a.grad).all()
        assert inp_a.grad is not None and torch.isfinite(inp_a.grad).all()


class TestNormalizationLayers:
    """Tests for L2NormLayer and LayerNormLayer."""

    @pytest.mark.parametrize("scale", [1.0, 3.0])
    def test_l2_norm_layer(self, scale: float) -> None:
        assert "l2_norm" in LAYERS
        assert LAYERS.get("l2_norm") is L2NormLayer
        assert _port_names(L2NormLayer.input_ports) == ("tokens",)
        assert _port_names(L2NormLayer.output_ports) == ("tokens",)

        torch.manual_seed(13)
        tokens = torch.randn(2, 5, 16)
        layer = L2NormLayer(scale=scale)
        out = layer(tokens)
        assert out.shape == tokens.shape

        norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
        assert torch.allclose(norms, torch.full_like(norms, scale), atol=1e-5)

    def test_layer_norm_layer(self) -> None:
        assert "layer_norm" in LAYERS
        assert LAYERS.get("layer_norm") is LayerNormLayer
        assert _port_names(LayerNormLayer.input_ports) == ("tokens",)
        assert _port_names(LayerNormLayer.output_ports) == ("tokens",)

        torch.manual_seed(17)
        dim = 16
        tokens = torch.randn(2, 5, dim)
        layer = LayerNormLayer(model_dim=dim, eps=1e-5)
        ref = nn.LayerNorm(dim, eps=1e-5)

        assert set(layer.state_dict().keys()) == {"weight", "bias"}
        assert torch.allclose(layer(tokens), ref(tokens), atol=1e-6)
