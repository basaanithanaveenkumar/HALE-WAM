"""NavikVLA sequence assembly blocks registered in ``Navik_VLA.core.registry.BLOCKS``."""

from Navik_VLA.nn.blocks.navik_vla.vla_query_gather_block import VlaQueryGatherBlock
from Navik_VLA.nn.blocks.navik_vla.vla_sequence_splice_block import VlaSequenceSpliceBlock

__all__ = [
    "VlaQueryGatherBlock",
    "VlaSequenceSpliceBlock",
]
