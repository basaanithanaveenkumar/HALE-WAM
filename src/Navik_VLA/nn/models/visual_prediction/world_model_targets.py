"""Which pictures the world model predicts, and where each sits in its channels."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from Navik_VLA.core.exceptions import NavikVLAConfigError

#: channels per spatial target, in the fixed order they are stacked
CHANNELS = {"rgb": 3, "depth": 1, "depth_residual": 1, "normal": 3, "optical_flow": 2}
#: patch-level latent targets (predicted as [N, P, D] inside MeanFlow DiT)
LATENT_TARGETS = {"dino": 384}
ALL_TARGETS = set(CHANNELS) | set(LATENT_TARGETS)
#: where each geometry/motion target sits in a teacher label ``[4|6, H, W]``
#: (log-depth [0], normal xyz [1,2,3], optical flow [4,5], depth_residual [6])
LABEL_CHANNELS = {"depth": [0], "depth_residual": [6], "normal": [1, 2, 3], "optical_flow": [4, 5]}


class WorldModelTargets:
    """Configurable world-model targets: any non-empty subset of ``rgb``, ``depth``, ``normal``,
    ``optical_flow``, and ``dino``.

    Spatial channels are stacked in fixed order: ``rgb`` (3), ``depth`` (1), ``normal`` (3),
    ``optical_flow`` (2). ``dino`` is a patch-level latent target ``[N, P, 384]``.
    """

    def __init__(self, names: Iterable[str]) -> None:
        wanted = list(names)
        unknown = set(wanted) - ALL_TARGETS
        if not wanted or unknown or len(set(wanted)) != len(wanted):
            raise NavikVLAConfigError(
                f"world model targets must be a non-empty subset of {list(CHANNELS) + list(LATENT_TARGETS)}, got {wanted}"
            )
        ordered = [name for name in CHANNELS if name in wanted] + [
            name for name in LATENT_TARGETS if name in wanted
        ]
        self.names = tuple(ordered)
        self.spatial_names = tuple(name for name in CHANNELS if name in wanted)

    @property
    def has_rgb(self) -> bool:
        return "rgb" in self.names

    @property
    def has_depth(self) -> bool:
        return "depth" in self.names

    @property
    def has_depth_residual(self) -> bool:
        return "depth_residual" in self.names

    @property
    def has_normal(self) -> bool:
        return "normal" in self.names

    @property
    def has_optical_flow(self) -> bool:
        return "optical_flow" in self.names

    @property
    def has_dino(self) -> bool:
        return "dino" in self.names

    @property
    def dino_dim(self) -> int:
        return LATENT_TARGETS["dino"] if self.has_dino else 0

    @property
    def geometry(self) -> tuple[str, ...]:
        """Targets derived from depth/normal/flow geometry teachers."""
        return tuple(name for name in self.spatial_names if name != "rgb")

    @property
    def spatial_surface_targets(self) -> tuple[str, ...]:
        """Depth and normal targets supervised by :class:`GeometryLoss`."""
        return tuple(name for name in self.spatial_names if name in ("depth", "normal"))

    @property
    def surface_geometry_channels(self) -> int:
        return sum(CHANNELS[name] for name in self.spatial_surface_targets)

    @property
    def depth_residual_channels(self) -> int:
        return CHANNELS["depth_residual"] if self.has_depth_residual else 0

    @property
    def channels(self) -> int:
        return sum(CHANNELS[name] for name in self.spatial_names)

    @property
    def rgb_channels(self) -> int:
        return CHANNELS["rgb"] if self.has_rgb else 0

    @property
    def optical_flow_channels(self) -> int:
        return CHANNELS["optical_flow"] if self.has_optical_flow else 0

    def slice(self, name: str) -> slice:
        """Channels of ``name`` in a predicted spatial frame."""
        start = sum(CHANNELS[n] for n in self.spatial_names[: self.spatial_names.index(name)])
        return slice(start, start + CHANNELS[name])

    def label_channels(self) -> list[int]:
        """Channels of a teacher label ``[4|6, H, W]`` that the predicted non-RGB targets need."""
        return [c for name in self.geometry for c in LABEL_CHANNELS[name]]

    def flow_weights(self, rgb_weight: float) -> torch.Tensor | None:
        """Per-channel weights of the flow error, mean 1: RGB is down-weighted next to geometry.
        ``None`` when there is only one kind of spatial target."""
        if len(self.spatial_names) <= 1 or not self.has_rgb:
            return None
        weights = torch.tensor(
            [rgb_weight if n == "rgb" else 1.0 for n in self.spatial_names for _ in range(CHANNELS[n])]
        )
        return weights / weights.mean()

    def __repr__(self) -> str:
        return f"WorldModelTargets({list(self.names)})"
