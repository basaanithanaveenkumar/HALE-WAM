"""Which pictures the world model predicts, and where each sits in its channels."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from Halo_VLA.exceptions import HaloVLAConfigError

#: channels per target, in the fixed order they are stacked
CHANNELS = {"rgb": 3, "depth": 1, "normal": 3}
#: where each geometry target sits in a teacher label ``[4, H, W]`` (log-depth, normal xyz)
LABEL_CHANNELS = {"depth": [0], "normal": [1, 2, 3]}


class WorldModelTargets:
    """``depth`` and ``normal`` by default; ``rgb`` only when asked for.

    Channels are stacked in the order RGB, depth, normal, whichever are present: ``[depth,
    normal]`` is 4 channels, ``[rgb, depth, normal]`` 7, ``[rgb]`` 3.

    Args:
        names: any non-empty subset of ``rgb``, ``depth``, ``normal``.
    """

    def __init__(self, names: Iterable[str]) -> None:
        wanted = list(names)
        unknown = set(wanted) - set(CHANNELS)
        if not wanted or unknown or len(set(wanted)) != len(wanted):
            raise HaloVLAConfigError(
                f"world model targets must be a non-empty subset of {list(CHANNELS)}, got {wanted}"
            )
        self.names = tuple(name for name in CHANNELS if name in wanted)

    @property
    def has_rgb(self) -> bool:
        return "rgb" in self.names

    @property
    def geometry(self) -> tuple[str, ...]:
        """The targets that come from a geometry teacher."""
        return tuple(name for name in self.names if name != "rgb")

    @property
    def channels(self) -> int:
        return sum(CHANNELS[name] for name in self.names)

    @property
    def rgb_channels(self) -> int:
        return CHANNELS["rgb"] if self.has_rgb else 0

    def slice(self, name: str) -> slice:
        """Channels of ``name`` in a predicted frame."""
        start = sum(CHANNELS[n] for n in self.names[: self.names.index(name)])
        return slice(start, start + CHANNELS[name])

    def label_channels(self) -> list[int]:
        """Channels of a teacher label ``[4, H, W]`` that the predicted geometry needs."""
        return [c for name in self.geometry for c in LABEL_CHANNELS[name]]

    def flow_weights(self, rgb_weight: float) -> torch.Tensor | None:
        """Per-channel weights of the flow error, mean 1: RGB is down-weighted next to geometry.
        ``None`` when there is only one kind of target."""
        if len(self.names) == 1 or not self.has_rgb:
            return None
        weights = torch.tensor(
            [rgb_weight if n == "rgb" else 1.0 for n in self.names for _ in range(CHANNELS[n])]
        )
        return weights / weights.mean()

    def __repr__(self) -> str:
        return f"WorldModelTargets({list(self.names)})"
