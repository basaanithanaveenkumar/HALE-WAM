"""Error raised when a cycle is detected in a node graph or block inheritance."""

from Navik_VLA.core.errors.node_error import NodeError


class CycleError(NodeError):
    """Raised when dependency edges form a cycle during topological sorting."""
