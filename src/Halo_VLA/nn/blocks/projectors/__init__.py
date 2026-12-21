"""Vision -> language connectors. Importing this package registers the built-in projector names."""

from Halo_VLA.nn.blocks.projectors.gated_cross_attention_projector import (
    GatedCrossAttentionProjector,
)
from Halo_VLA.nn.blocks.projectors.image_projector import ImageProjector
from Halo_VLA.nn.blocks.projectors.pixel_unshuffle_projector import PixelUnshuffleProjector
from Halo_VLA.nn.blocks.projectors.qformer import QFormer
from Halo_VLA.nn.blocks.projectors.registry import (
    IMAGE_PROJECTORS,
    PROJECTOR_TYPES,
    build_image_projector,
)

__all__ = [
    "IMAGE_PROJECTORS",
    "PROJECTOR_TYPES",
    "GatedCrossAttentionProjector",
    "ImageProjector",
    "PixelUnshuffleProjector",
    "QFormer",
    "build_image_projector",
]
