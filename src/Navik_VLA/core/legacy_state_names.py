"""Old module names of ``NavikVLM`` and how weights saved under them are read."""

from __future__ import annotations

from typing import Any

#: old attribute of ``NavikVLM`` -> its name now
RENAMED_MODULES = {
    "vis_enc": "vit_vision_encoder",
    "decoder_transformer": "causal_decoder",
    "token_emb": "token_embedding",
    "pos_embed": "positional_encoding",
    "flow_decoder": "flow_matching_action_decoder",
    "visual_predictor": "meanflow_visual_predictor",
}
#: containers a ``NavikVLM`` may sit in inside a saved state dict
WRAPPERS = ("module", "system2", "model")


def rename_legacy_keys(state: dict[str, Any]) -> dict[str, Any]:
    """``state`` with old ``NavikVLM`` module names replaced.

    Only the module directly under the model is renamed: encoders and the DiT have their own
    members with some of the same names (``pos_embed``), which must stay.
    """
    renamed = {}
    for key, value in state.items():
        parts = key.split(".")
        index = 0
        while index < len(parts) - 1 and parts[index] in WRAPPERS:
            index += 1
        parts[index] = RENAMED_MODULES.get(parts[index], parts[index])
        renamed[".".join(parts)] = value
    return renamed
