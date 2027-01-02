"""Evaluation cannot run on the given model/data combination."""

from __future__ import annotations

from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError


class EvaluationError(NavikVLAError, ValueError):
    """The validation data is empty or incompatible with the evaluator (e.g. action width mismatch).
    """
