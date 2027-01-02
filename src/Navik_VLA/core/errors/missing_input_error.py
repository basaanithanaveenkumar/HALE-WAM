"""Error raised when a required node input port is missing or unused."""

from Navik_VLA.core.errors.node_error import NodeError


class MissingInputError(NodeError):
    """Raised when a required input port is not supplied or a parent input is unused."""
