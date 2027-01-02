"""Complete neural network models, registered in ``Navik_VLA.core.registry.MODELS``."""

from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.models.backbones.decoder_transformer import DecoderTransformer
from Navik_VLA.nn.models.backbones.dit import DiT
from Navik_VLA.nn.models.backbones.vision_transformer import VisTransformer
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.nn.models.mot.mot_transformer import MoTTransformer
from Navik_VLA.nn.models.ouro_backbone_adapter import OuroBackboneAdapter
from Navik_VLA.nn.models.visual_prediction.rgb_frame_predictor import RGBFramePredictor
from Navik_VLA.nn.models.vita.vita_policy import VitaPolicy

for _name, _cls in (
    ("navik_vlm", NavikVLM),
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
    "NavikVLM",
    "MoTTransformer",
    "OuroBackboneAdapter",
    "RGBFramePredictor",
    "VisTransformer",
    "VitaPolicy",
]
