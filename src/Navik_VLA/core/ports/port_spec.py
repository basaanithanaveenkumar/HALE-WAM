"""Pure-PyTorch PortSpec declaration for Section 9 node contracts."""

from __future__ import annotations

from dataclasses import dataclass

_VALID_DTYPES = ("floating", "int64", "bool")


@dataclass(frozen=True)
class PortSpec:
    """Declares a named tensor input or output port on a layer, block, model, loss, or metric."""

    name: str
    shape: tuple[str | int, ...]
    dtype: str
    optional: bool = False
    variadic: bool = False

    def __post_init__(self) -> None:
        """Validate port name and dtype family."""
        if not self.name or not self.name.strip():
            raise ValueError("PortSpec.name must be a non-empty string.")
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(
                f"PortSpec '{self.name}': dtype must be one of {_VALID_DTYPES}, "
                f"got {self.dtype!r}."
            )
