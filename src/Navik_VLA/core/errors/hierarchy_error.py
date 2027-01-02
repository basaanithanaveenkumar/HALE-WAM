"""Error raised when a node graph violates layer/block/model hierarchy rules."""

from Navik_VLA.core.errors.node_error import NodeError


class HierarchyError(NodeError):
    """Raised when a parent node contains an illegal child node level."""
