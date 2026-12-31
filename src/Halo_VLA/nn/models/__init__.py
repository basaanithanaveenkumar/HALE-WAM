"""Complete neural network models, registered in ``Halo_VLA.core.registry.MODELS``."""

from Halo_VLA.core.registry import MODELS
from Halo_VLA.nn.models.backbones.decoder_transformer import DecoderTransformer
from Halo_VLA.nn.models.backbones.dit import DiT
from Halo_VLA.nn.models.backbones.vision_transformer import VisTransformer
from Halo_VLA.nn.models.halo_vla import HaloVLM
from Halo_VLA.nn.models.mot.mot_transformer import MoTTransformer
from Halo_VLA.nn.models.ouro_backbone_adapter import OuroBackboneAdapter
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Halo_VLA.nn.models.vita.vita_policy import VitaPolicy

for _name, _cls in (
    ("halo_vlm", HaloVLM),
    ("decoder_transformer", DecoderTransformer),
    ("dit", DiT),
    ("vision_transformer", VisTransformer),
    ("vis_transformer", VisTransformer),
    ("mot_transformer", MoTTransformer),
    ("ouro_backbone", OuroBackboneAdapter),
    ("vita_policy", VitaPolicy),
    ("rgb_frame_predictor", RGBFramePredictor),
):
    if _name not in MODELS:
        MODELS.add(_name, _cls)

__all__ = [
    "DecoderTransformer",
    "DiT",
    "HaloVLM",
    "MoTTransformer",
    "OuroBackboneAdapter",
    "RGBFramePredictor",
    "VisTransformer",
    "VitaPolicy",
]
