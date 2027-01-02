"""A dataset root directory does not exist."""

from __future__ import annotations

from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError


class DatasetNotFoundError(NavikVLAError, FileNotFoundError):
    """``data_root`` (or a dataset sub-path) does not exist or is not a directory.
    """
