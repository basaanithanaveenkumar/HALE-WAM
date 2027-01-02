"""Section 9.3 recurrent input-injection layers."""

from __future__ import annotations

from Navik_VLA.nn.layers.injection.concat_projection import ConcatProjection
from Navik_VLA.nn.layers.injection.gated_interpolation import GatedInterpolation
from Navik_VLA.nn.layers.injection.normalized_add import NormalizedAdd

__all__ = ["ConcatProjection", "GatedInterpolation", "NormalizedAdd"]
