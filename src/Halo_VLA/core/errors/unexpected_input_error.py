"""Error raised when an undeclared or duplicate input is passed to a node."""

from Halo_VLA.core.errors.node_error import NodeError


class UnexpectedInputError(NodeError):
    """Raised when a caller or YAML config supplies an undeclared or duplicate input."""
