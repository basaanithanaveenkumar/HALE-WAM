"""Navik-VLA exception hierarchy.

.. code-block:: text

    HaleCoreError                         (hale_core.exceptions)
    └-- NavikVLAError
        ├-- NavikVLAConfigError            (also hale_core ConfigError, ValueError)
        ├-- ModelInputError               (also ValueError)
        ├-- ModelStateError               (also RuntimeError)
        ├-- DatasetNotFoundError          (also FileNotFoundError)
        ├-- CheckpointNotFoundError       (also FileNotFoundError)
        ├-- EvaluationError               (also ValueError)

Each class also derives from the built-in exception it replaced, so code and tests written
against ``ValueError``/``RuntimeError``/``FileNotFoundError`` keep working. Missing optional
packages raise :class:`hale_core.exceptions.MissingDependencyError` (an ``ImportError``).
"""

from Navik_VLA.core.exceptions.checkpoint_not_found_error import CheckpointNotFoundError
from Navik_VLA.core.exceptions.dataset_not_found_error import DatasetNotFoundError
from Navik_VLA.core.exceptions.evaluation_error import EvaluationError
from Navik_VLA.core.exceptions.navik_vla_config_error import NavikVLAConfigError
from Navik_VLA.core.exceptions.navik_vla_error import NavikVLAError
from Navik_VLA.core.exceptions.model_input_error import ModelInputError
from Navik_VLA.core.exceptions.model_state_error import ModelStateError

__all__ = [
    "CheckpointNotFoundError",
    "DatasetNotFoundError",
    "EvaluationError",
    "NavikVLAConfigError",
    "NavikVLAError",
    "ModelInputError",
    "ModelStateError",
]
