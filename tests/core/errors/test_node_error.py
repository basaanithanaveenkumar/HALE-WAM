"""Tests for NodeError and all 12 domain-specific error subclasses."""
from __future__ import annotations

import pytest

from Navik_VLA.core.errors import (
    ConfigSchemaError,
    CycleError,
    DTypeMismatchError,
    DuplicateNameError,
    HierarchyError,
    LicenseViolationError,
    MissingInputError,
    NodeError,
    OutputContractError,
    ShapeMismatchError,
    UnexpectedInputError,
    UnknownReferenceError,
    UnknownTypeError,
)
from Navik_VLA.core.errors.node_error import NodeError as DirectNodeError

ALL_SUBCLASSES = [
    ConfigSchemaError,
    UnknownTypeError,
    DuplicateNameError,
    HierarchyError,
    MissingInputError,
    UnexpectedInputError,
    UnknownReferenceError,
    CycleError,
    ShapeMismatchError,
    DTypeMismatchError,
    OutputContractError,
    LicenseViolationError,
]


def test_node_error_reexport_identity() -> None:
    """NodeError exported from package root matches node_error module."""
    assert NodeError is DirectNodeError
    assert issubclass(NodeError, Exception)


@pytest.mark.parametrize("error_cls", ALL_SUBCLASSES)
def test_subclass_inherits_node_error_and_preserves_message(
    error_cls: type[NodeError],
) -> None:
    """Every error subclass inherits from NodeError and keeps its message."""
    assert issubclass(error_cls, NodeError)
    msg = f"actionable failure for {error_cls.__name__} at node.path"
    with pytest.raises(NodeError) as exc_info:
        raise error_cls(msg)
    assert isinstance(exc_info.value, error_cls)
    assert str(exc_info.value) == msg
