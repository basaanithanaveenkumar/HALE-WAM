"""Size of the HALE-WAM trunk (defaults: the small "pico" preset at 112 px)."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class TrunkConfig(StrictModel):
    """Keyword arguments of :class:`~Navik_VLA.core.config.NavikVLMConfig` that this run changes."""

    vla_config: str | None = None
    img_size: int = Field(112, gt=0)
    patch_size: int = Field(16, gt=0)
    emb_dim: int = Field(256, gt=0)
    num_layers: int = Field(2, gt=0)
    num_heads: int = Field(8, gt=0)
    tokenizer: str = "HuggingFaceTB/cosmo2-tokenizer"
    use_world_model: bool = False
    use_world_tokens: bool = True
    llm_lora_r: int | None = Field(None, ge=1)
    llm_lora_alpha: int | None = Field(None, ge=1)
