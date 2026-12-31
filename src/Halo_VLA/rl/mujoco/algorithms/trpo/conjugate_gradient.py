"""Solve ``A x = b`` for a symmetric positive-definite ``A`` known only through ``A v``."""

from __future__ import annotations

from collections.abc import Callable

import torch


def conjugate_gradient(
    matrix_vector: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    iterations: int,
    tolerance: float = 1e-10,
) -> torch.Tensor:
    """At most ``iterations`` conjugate-gradient steps from ``x = 0``; stops once the squared
    residual is below ``tolerance``. Exact after ``len(b)`` steps in exact arithmetic."""
    x = torch.zeros_like(b)
    residual, direction = b.clone(), b.clone()
    squared = residual @ residual
    for _ in range(iterations):
        if squared < tolerance:
            break
        product = matrix_vector(direction)
        step = squared / (direction @ product)
        x += step * direction
        residual -= step * product
        new_squared = residual @ residual
        direction = residual + (new_squared / squared) * direction
        squared = new_squared
    return x
