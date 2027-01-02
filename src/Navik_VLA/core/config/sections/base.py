"""Shared machinery of the Navik-VLA run-config sections.

Every section knows how its fields reach ``scripts/train.py``: as an argparse argument
(``ARGS``: field -> dest) or a ``NavikVLMConfig`` override (``OVERRIDES``: field -> field).
Only fields explicitly set in YAML are forwarded, and unused fields for an inactive ``choice``
raise :class:`NavikVLAConfigError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

from hale_core.config.sections.common import StrictModel

from Navik_VLA.core.exceptions import NavikVLAConfigError


class VLASection(StrictModel):
    """Run-config section that maps explicitly set fields and rejects inactive sibling fields."""

    #: field -> ``scripts/train.py`` argparse dest.
    ARGS: ClassVar[dict[str, str]] = {}
    #: field -> ``NavikVLMConfig`` field (architecture settings without a CLI flag).
    OVERRIDES: ClassVar[dict[str, str]] = {}

    def _require_allowed_fields(self, slot: str, choice: str, allowed: Iterable[str]) -> None:
        """Raise :class:`NavikVLAConfigError` if the user configured fields unused by ``choice``."""
        allowed_set = set(allowed)
        unused = sorted((self.model_fields_set - {"choice"}) - allowed_set)
        if unused:
            allowed_str = ", ".join(sorted(allowed_set)) if allowed_set else "none"
            raise NavikVLAConfigError(
                f"{slot} choice={choice!r} does not accept unused field(s) {unused}; "
                f"allowed fields: [{allowed_str}]"
            )

    def explicitly_set(self) -> dict[str, Any]:
        """Fields given in the YAML (or constructor), excluding nested sections."""
        return {k: getattr(self, k) for k in self.model_fields_set if not isinstance(getattr(self, k), VLASection)}

    def train_arguments(self) -> dict[str, Any]:
        """``{argparse dest: value}`` for this section and its nested sections."""
        out = {self.ARGS[k]: v for k, v in self.explicitly_set().items() if k in self.ARGS}
        for child in self._children():
            out.update(child.train_arguments())
        return out

    def model_overrides(self) -> dict[str, Any]:
        """``{NavikVLMConfig field: value}`` for this section and its nested sections."""
        out = {self.OVERRIDES[k]: v for k, v in self.explicitly_set().items() if k in self.OVERRIDES}
        for child in self._children():
            out.update(child.model_overrides())
        return out

    def _children(self) -> list[VLASection]:
        return [v for k in type(self).model_fields if isinstance(v := getattr(self, k), VLASection)]
