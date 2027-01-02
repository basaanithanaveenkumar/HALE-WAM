"""Error raised when duplicate node, block, or registry names are declared."""

from Navik_VLA.core.errors.node_error import NodeError


class DuplicateNameError(NodeError):
    """Raised when a node, port, or component name is registered more than once."""
