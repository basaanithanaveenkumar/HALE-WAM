"""Error raised when a node reference points to an unknown input, sibling, or port."""

from Halo_VLA.core.errors.node_error import NodeError


class UnknownReferenceError(NodeError):
    """Raised when a wiring reference cannot be resolved within the current graph."""
