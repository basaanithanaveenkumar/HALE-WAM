"""Short names for the judge models we have checked, and their Hub ids."""

from __future__ import annotations

#: alias -> Hugging Face repo id, so a config does not have to spell the id out
VLM_MODELS: dict[str, str] = {
    "qwen3-vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen2.5-vl-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2_5_vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "smolvlm2-500m": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "smolvlm2_256m": "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "visionpsy2-490m": "qvac/VisionPsy2-490M",
}


def resolve_model_id(name: str) -> str:
    """Return the Hub id for an alias in :data:`VLM_MODELS`, or ``name`` unchanged.

    Passing a full Hub id keeps working, so a new model needs no code change.
    """
    return VLM_MODELS.get(name, name)
