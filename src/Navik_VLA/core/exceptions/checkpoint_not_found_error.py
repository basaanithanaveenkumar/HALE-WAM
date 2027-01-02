"""A checkpoint file to resume or evaluate from does not exist."""

from __future__ import annotations

from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError


class CheckpointNotFoundError(NavikVLAError, FileNotFoundError):
    """The checkpoint path given on the command line or in a config does not exist.
    """
