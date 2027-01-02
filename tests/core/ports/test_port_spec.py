"""Tests for PortSpec dataclass validation and immutability."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from Navik_VLA.core.ports.port_spec import PortSpec


@pytest.mark.parametrize("dtype", ["floating", "int64", "bool"])
def test_port_spec_valid_dtypes(dtype: str) -> None:
    """PortSpec accepts all three Section 9.2 dtype families."""
    spec = PortSpec(name="x", shape=("B", "T", 8), dtype=dtype)
    assert spec.name == "x"
    assert spec.shape == ("B", "T", 8)
    assert spec.dtype == dtype
    assert spec.optional is False
    assert spec.variadic is False


def test_port_spec_optional_variadic_and_ellipsis() -> None:
    """PortSpec supports optional/variadic flags and leading ellipsis dims."""
    spec = PortSpec(
        name="mask",
        shape=("...", "T"),
        dtype="bool",
        optional=True,
        variadic=True,
    )
    assert spec.optional is True
    assert spec.variadic is True
    assert spec.shape == ("...", "T")


def test_port_spec_is_frozen() -> None:
    """PortSpec instances are immutable."""
    spec = PortSpec(name="x", shape=("B", 4), dtype="floating")
    with pytest.raises(FrozenInstanceError):
        spec.name = "y"  # type: ignore[misc]


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_port_spec_rejects_empty_name(bad_name: str) -> None:
    """Empty or blank port names raise ValueError."""
    with pytest.raises(ValueError):
        PortSpec(name=bad_name, shape=("B", 4), dtype="floating")


@pytest.mark.parametrize("bad_dtype", ["float32", "bf16", "int32", "uint8", ""])
def test_port_spec_rejects_invalid_dtype(bad_dtype: str) -> None:
    """Dtype families outside (floating, int64, bool) raise ValueError."""
    with pytest.raises(ValueError):
        PortSpec(name="x", shape=("B", 4), dtype=bad_dtype)
