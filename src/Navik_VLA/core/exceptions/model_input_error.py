"""Tensors or batches passed to a Navik-VLA module that it cannot use."""

from __future__ import annotations

from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError


class ModelInputError(NavikVLAError, ValueError):
    """A forward/loss call received inputs with the wrong shape or missing required entries
    (e.g. no ``<halo_action>`` token in ``input_ids``).
    """
