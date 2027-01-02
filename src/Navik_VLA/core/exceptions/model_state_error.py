"""A model is not in a state that allows the requested operation."""

from __future__ import annotations

from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError


class ModelStateError(NavikVLAError, RuntimeError):
    """The model was built in a way that cannot serve the call (e.g. no decoder layers to hook,
    a world model that produced no prediction).
    """
