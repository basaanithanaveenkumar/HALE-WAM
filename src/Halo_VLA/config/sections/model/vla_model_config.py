"""Halo-VLA architecture; nested sections as in Hale-VLM (``vision``, ``llm``)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from Halo_VLA.config.sections.base import VLASection
from Halo_VLA.config.sections.dual_system import DualSystemSection
from Halo_VLA.config.sections.llm import LLMConfig
from Halo_VLA.config.sections.vision import VisionConfig

from .action_config import ActionConfig
from .decoder_config import DecoderConfig
from .moe_config import MoEConfig
from .mot_config import MoTConfig
from .world_model_config import WorldModelConfig


class VLAModelConfig(VLASection):
    """Halo-VLA architecture; nested sections as in Hale-VLM (``vision``, ``llm``)."""

    OVERRIDES = {"emb_dim": "emb_dim", "max_position_embeddings": "max_position_embeddings",
                 "gradient_checkpointing": "gradient_checkpointing",
                 "pos_encoding": "pos_encoding", "rope_theta": "rope_theta"}

    emb_dim: int = 512
    pos_encoding: Literal["rope", "learned"] = "rope"
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2000
    gradient_checkpointing: bool = True
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    moe: MoEConfig = Field(default_factory=MoEConfig)
    mot: MoTConfig = Field(default_factory=MoTConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    dual_system: DualSystemSection = Field(default_factory=DualSystemSection)
