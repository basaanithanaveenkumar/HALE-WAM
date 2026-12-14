"""Short names for the judge models we have checked, and their Hub ids."""

from __future__ import annotations

#: alias -> Hugging Face repo id, so a config does not have to spell the id out
VLM_MODELS: dict[str, str] = {
    "lfm3_vl_2b": "LiquidAI/LFM3-VL-2B",
    "qwen2_5_vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "smolvlm2_256m": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
}


def resolve_model_id(name: str) -> str:
    """Return the Hub id for an alias in :data:`VLM_MODELS`, or ``name`` unchanged.

    Passing a full Hub id keeps working, so a new model needs no code change.
    """
    return VLM_MODELS.get(name, name)
