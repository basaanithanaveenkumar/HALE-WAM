"""Composable neural network blocks, registered in ``Navik_VLA.core.registry.BLOCKS``."""

from Navik_VLA.core.registry import BLOCKS
from Navik_VLA.nn.blocks.act_flow_block import ACTFlowBlock
from Navik_VLA.nn.blocks.attention.gated_cross_attention_block import GatedCrossAttentionBlock
from Navik_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock
from Navik_VLA.nn.blocks.dit.dit_conditioning_block import DiTConditioningBlock
from Navik_VLA.nn.blocks.dit.dit_patch_embed_block import DiTPatchEmbedBlock
from Navik_VLA.nn.blocks.dit.dit_unpatch_head import DiTUnpatchHead
from Navik_VLA.nn.blocks.dit_block import DiTBlock
from Navik_VLA.nn.blocks.embeddings.patch_pos_embedding_block import PatchPosEmbeddingBlock
from Navik_VLA.nn.blocks.embeddings.token_embedding_block import TokenEmbeddingBlock
from Navik_VLA.nn.blocks.feed_forward import FeedForward
from Navik_VLA.nn.blocks.navik_vla.vla_query_gather_block import VlaQueryGatherBlock
from Navik_VLA.nn.blocks.navik_vla.vla_sequence_splice_block import VlaSequenceSpliceBlock
from Navik_VLA.nn.blocks.heads.conv_patch_decoder import ConvPatchDecoder
from Navik_VLA.nn.blocks.heads.dino_latent_pixel_decoder import DinoLatentPixelDecoder
from Navik_VLA.nn.blocks.heads.ego_motion_head import EgoMotionHead
from Navik_VLA.nn.blocks.heads.flow_action_decoder import FlowActionDecoder
from Navik_VLA.nn.blocks.heads.latent_spatial_prior import LatentSpatialPrior
from Navik_VLA.nn.blocks.heads.lm_head import LMHead
from Navik_VLA.nn.blocks.heads.modality_pixel_head import ModalityPixelHead
from Navik_VLA.nn.blocks.heads.multi_camera_ego_motion_head import MultiCameraEgoMotionHead
from Navik_VLA.nn.blocks.heads.repa_projector import RepaProjector
from Navik_VLA.nn.blocks.heads.state_encoder import StateEncoder
from Navik_VLA.nn.blocks.lifting.spatial_lifter import SpatialLifter
from Navik_VLA.nn.blocks.moe.deepseek_moe import DeepseekMoE
from Navik_VLA.nn.blocks.mot.mot_block import MoTBlock
from Navik_VLA.nn.blocks.nimbus_transformer import NimbusTransformer
from Navik_VLA.nn.blocks.nimbus_transformer_block import NimbusTransformerBlock
from Navik_VLA.nn.blocks.normalization.output_norm_block import OutputNormBlock
from Navik_VLA.nn.blocks.qformer_layer import QFormerLayer
from Navik_VLA.nn.blocks.spatial_context_cross_attn import SpatialContextCrossAttention
from Navik_VLA.nn.blocks.temporal_dit_block import TemporalDiTBlock
from Navik_VLA.nn.blocks.transformer_block import TransformerBlock
from Navik_VLA.nn.blocks.visual_prediction.world_conditioning_block import WorldConditioningBlock

for _name, _cls in (
    ("transformer_block", TransformerBlock),
    ("dit_block", DiTBlock),
    ("temporal_dit_block", TemporalDiTBlock),
    ("act_flow_block", ACTFlowBlock),
    ("feed_forward", FeedForward),
    ("qformer_layer", QFormerLayer),
    ("spatial_context_cross_attn", SpatialContextCrossAttention),
    ("gated_cross_attention_block", GatedCrossAttentionBlock),
    ("residual_conv_block", ResidualConvBlock),
    ("deepseek_moe", DeepseekMoE),
    ("mot_block", MoTBlock),
    ("nimbus_transformer", NimbusTransformer),
    ("nimbus_transformer_block", NimbusTransformerBlock),
    ("flow_action_decoder", FlowActionDecoder),
    ("state_encoder", StateEncoder),
    ("lm_head", LMHead),
    ("ego_motion_head", EgoMotionHead),
    ("multi_camera_ego_motion_head", MultiCameraEgoMotionHead),
    ("conv_patch_decoder", ConvPatchDecoder),
    ("dino_latent_pixel_decoder", DinoLatentPixelDecoder),
    ("repa_projector", RepaProjector),
    ("modality_pixel_head", ModalityPixelHead),
    ("latent_spatial_prior", LatentSpatialPrior),
    ("spatial_lifter", SpatialLifter),
    ("patch_pos_embedding_block", PatchPosEmbeddingBlock),
    ("token_embedding_block", TokenEmbeddingBlock),
    ("output_norm", OutputNormBlock),
    ("dit_patch_embed_block", DiTPatchEmbedBlock),
    ("dit_conditioning_block", DiTConditioningBlock),
    ("dit_unpatch_head", DiTUnpatchHead),
    ("world_conditioning_block", WorldConditioningBlock),
    ("vla_sequence_splice_block", VlaSequenceSpliceBlock),
    ("vla_query_gather_block", VlaQueryGatherBlock),
):
    if _name not in BLOCKS:
        BLOCKS.add(_name, _cls)

__all__ = [
    "ACTFlowBlock",
    "ConvPatchDecoder",
    "DeepseekMoE",
    "DinoLatentPixelDecoder",
    "DiTBlock",
    "DiTConditioningBlock",
    "DiTPatchEmbedBlock",
    "DiTUnpatchHead",
    "EgoMotionHead",
    "FeedForward",
    "FlowActionDecoder",
    "GatedCrossAttentionBlock",
    "LMHead",
    "LatentSpatialPrior",
    "MoTBlock",
    "ModalityPixelHead",
    "MultiCameraEgoMotionHead",
    "NimbusTransformer",
    "NimbusTransformerBlock",
    "OutputNormBlock",
    "PatchPosEmbeddingBlock",
    "QFormerLayer",
    "RepaProjector",
    "ResidualConvBlock",
    "SpatialContextCrossAttention",
    "SpatialLifter",
    "StateEncoder",
    "TemporalDiTBlock",
    "TokenEmbeddingBlock",
    "TransformerBlock",
    "VlaQueryGatherBlock",
    "VlaSequenceSpliceBlock",
    "WorldConditioningBlock",
]
