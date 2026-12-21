"""Single-operation neural network layers, registered in ``Halo_VLA.core.registry.LAYERS``."""

from Halo_VLA.core.registry import LAYERS
from Halo_VLA.nn.layers.attention.head_attention import HeadAttn
from Halo_VLA.nn.layers.attention.multi_head_attention import MultiHeadAttn
from Halo_VLA.nn.layers.embeddings.ego_motion_embedder import EgoMotionEmbedder
from Halo_VLA.nn.layers.embeddings.patch_embedding import PatchEmb
from Halo_VLA.nn.layers.lora_linear import LoRALinear
from Halo_VLA.nn.layers.positional.learned_positional_encoding import LearnedPositionalEncoding
from Halo_VLA.nn.layers.positional.rotary_positional_encoding import RotaryPositionalEncoding
from Halo_VLA.nn.layers.positional.scalar_timestep_embedder import ScalarTimestepEmbedder
from Halo_VLA.nn.layers.positional.sinusoidal_time_embedding import SinusoidalTimeEmbedding
from Halo_VLA.nn.layers.vita.qk_norm_attention import QKNormAttention
from Halo_VLA.nn.layers.vita.rms_norm import RMSNorm

for _name, _cls in (
    ("multi_head_attention", MultiHeadAttn),
    ("head_attention", HeadAttn),
    ("patch_embedding", PatchEmb),
    ("ego_motion_embedder", EgoMotionEmbedder),
    ("lora_linear", LoRALinear),
    ("rms_norm", RMSNorm),
    ("qk_norm_attention", QKNormAttention),
    ("rotary_positional_encoding", RotaryPositionalEncoding),
    ("learned_positional_encoding", LearnedPositionalEncoding),
    ("sinusoidal_time_embedding", SinusoidalTimeEmbedding),
    ("scalar_timestep_embedder", ScalarTimestepEmbedder),
):
    if _name not in LAYERS:
        LAYERS.add(_name, _cls)

__all__ = [
    "EgoMotionEmbedder",
    "HeadAttn",
    "LearnedPositionalEncoding",
    "LoRALinear",
    "MultiHeadAttn",
    "PatchEmb",
    "QKNormAttention",
    "RMSNorm",
    "RotaryPositionalEncoding",
    "ScalarTimestepEmbedder",
    "SinusoidalTimeEmbedding",
]
