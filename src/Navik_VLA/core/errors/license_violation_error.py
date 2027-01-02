"""Error raised when a dataset, weight, or record violates commercial license policy."""

from Navik_VLA.core.errors.node_error import NodeError


class LicenseViolationError(NodeError):
    """Raised when a dataset, checkpoint, or record license is disallowed or missing."""
