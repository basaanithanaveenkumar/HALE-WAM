"""Error raised when a module return value violates its declared output ports."""

from Navik_VLA.core.errors.node_error import NodeError


class OutputContractError(NodeError):
    """Raised when a node output spec or runtime return value mismatches output_ports."""
