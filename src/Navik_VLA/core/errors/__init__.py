"""Structured error types for HALE-WAM config validation, node contracts, and runtime checks."""

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.duplicate_name_error import DuplicateNameError
from Navik_VLA.core.errors.hierarchy_error import HierarchyError
from Navik_VLA.core.errors.license_violation_error import LicenseViolationError
from Navik_VLA.core.errors.missing_input_error import MissingInputError
from Navik_VLA.core.errors.node_error import NodeError
from Navik_VLA.core.errors.output_contract_error import OutputContractError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.errors.unexpected_input_error import UnexpectedInputError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError

__all__ = [
    "ConfigSchemaError",
    "CycleError",
    "DTypeMismatchError",
    "DuplicateNameError",
    "HierarchyError",
    "LicenseViolationError",
    "MissingInputError",
    "NodeError",
    "OutputContractError",
    "ShapeMismatchError",
    "UnexpectedInputError",
    "UnknownReferenceError",
    "UnknownTypeError",
]
