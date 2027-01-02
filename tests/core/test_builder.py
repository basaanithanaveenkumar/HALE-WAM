"""Unit tests for Navik_VLA.core.builder from the Wave 1 public API specification."""

import pytest
import torch
from torch import Tensor, nn

from Navik_VLA.core.builder import build_from_config
from Navik_VLA.core.registry import NamedRegistry, RegistryError


class AffineLayer(nn.Module):
    """Deterministic elementwise affine module for builder verification."""

    def __init__(self, in_features: int, scale: float = 1.0, bias: float = 0.0) -> None:
        super().__init__()
        self.in_features = in_features
        self.scale = scale
        self.bias = bias

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply elementwise affine transform to inputs of shape (B, D)."""
        # Step 1: scale the input features.
        scaled = inputs * self.scale  # (B, D)
        # Step 2: add scalar bias offset.
        return scaled + self.bias  # (B, D)


def _make_constant_vector(length: int, fill_value: float = 1.0) -> Tensor:
    """Build a 1-D CPU tensor filled with fill_value."""
    return torch.full((length,), fill_value, dtype=torch.float32)


def _default_marker() -> str:
    """Zero-argument factory function for minimal config verification."""
    return "ready"


def test_build_module_from_config_and_forward_values() -> None:
    """Spec 2 / Section 4: build_from_config instantiates class and preserves math & grads."""
    torch.manual_seed(7)
    registry = NamedRegistry("builder_modules")
    registry.add("affine", AffineLayer)

    cfg = {"type": "affine", "in_features": 3, "scale": 2.0, "bias": -0.5}
    module = build_from_config(registry, cfg)

    assert isinstance(module, AffineLayer)
    assert (module.in_features, module.scale, module.bias) == (3, 2.0, -0.5)

    inputs = torch.tensor([[1.0, 0.0, -2.0]], dtype=torch.float32, requires_grad=True)
    outputs = module(inputs)
    expected = torch.tensor([[1.5, -0.5, -4.5]], dtype=torch.float32)
    # 1e-6 tolerance accounts for single-precision IEEE-754 float32 arithmetic.
    assert torch.allclose(outputs, expected, atol=1e-6, rtol=0.0)

    outputs.sum().backward()
    assert inputs.grad is not None
    assert torch.allclose(inputs.grad, torch.full((1, 3), 2.0), atol=1e-6, rtol=0.0)


def test_build_callable_and_zero_arg_config() -> None:
    """Spec 2: build_from_config invokes registered callables and type-only configs."""
    registry = NamedRegistry("builder_callables")
    registry.add("const_vec", _make_constant_vector)
    registry.add("marker", _default_marker)

    vector = build_from_config(registry, {"type": "const_vec", "length": 4, "fill_value": 3.5})
    assert torch.equal(vector, torch.tensor([3.5, 3.5, 3.5, 3.5], dtype=torch.float32))
    assert build_from_config(registry, {"type": "marker"}) == "ready"


def test_extra_kwargs_merge_and_override_config() -> None:
    """Spec 2: extra_kwargs merge with remaining cfg keys and override conflicting keys."""
    registry = NamedRegistry("builder_overrides")
    registry.add("affine", AffineLayer)

    cfg = {"type": "affine", "in_features": 2, "scale": 2.0}
    module = build_from_config(registry, cfg, scale=5.0, bias=1.0)

    assert (module.in_features, module.scale, module.bias) == (2, 5.0, 1.0)
    inputs = torch.tensor([[2.0, -1.0]], dtype=torch.float32)
    expected = torch.tensor([[11.0, -4.0]], dtype=torch.float32)
    # 1e-6 tolerance accounts for single-precision IEEE-754 float32 arithmetic.
    assert torch.allclose(module(inputs), expected, atol=1e-6, rtol=0.0)


def test_build_does_not_mutate_input_config() -> None:
    """Spec 2: build_from_config does not strip 'type' from the caller's config dict."""
    registry = NamedRegistry("builder_immutability")
    registry.add("affine", AffineLayer)

    cfg = {"type": "affine", "in_features": 2, "scale": 3.0}
    first_instance = build_from_config(registry, cfg)
    second_instance = build_from_config(registry, cfg)

    assert cfg == {"type": "affine", "in_features": 2, "scale": 3.0}
    assert first_instance is not second_instance


def test_missing_type_key_raises_value_error() -> None:
    """Spec 2: missing 'type' key in cfg raises ValueError."""
    registry = NamedRegistry("builder_missing_type")
    registry.add("affine", AffineLayer)

    with pytest.raises(ValueError):
        build_from_config(registry, {})

    with pytest.raises(ValueError):
        build_from_config(registry, {"in_features": 4, "scale": 2.0})

    with pytest.raises(ValueError):
        build_from_config(registry, {"in_features": 4}, scale=1.0)


def test_unknown_type_and_invalid_kwargs_raise_errors() -> None:
    """Spec 2: unknown cfg['type'] raises KeyError/RegistryError; bad kwargs raise TypeError."""
    registry = NamedRegistry("builder_errors")
    registry.add("affine", AffineLayer)

    with pytest.raises((KeyError, RegistryError)):
        build_from_config(registry, {"type": "unregistered_block", "in_features": 4})

    with pytest.raises(TypeError):
        build_from_config(registry, {"type": "affine", "in_features": 4, "unknown_param": 9})
