"""
Universal special token registry for Navik-VLA.

Works across any tokenizer (Qwen, SmolLM, Gemma, Cosmo2) so structural VLA tokens
(``<image>``, ``<halo_action>``, ``<state>``, ``<halo_world_video>``) and discrete action
tokens (``<act_0>`` .. ``<act_{bins-1}>``) always share one universal registration path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_TOKENS_FILE = Path(__file__).parent / "special_tokens.json"


def load_special_tokens() -> dict[str, Any]:
    """Load and return the special tokens config dict."""
    with open(_TOKENS_FILE) as f:
        return json.load(f)


SPECIAL_TOKENS: dict[str, Any] = load_special_tokens()


def get_token(name: str) -> str:
    """Get token string by key, e.g. 'image_token' -> '<image>'."""
    return SPECIAL_TOKENS[name]


def get_token_id(name: str) -> int:
    """Get default token ID by key (cosmo2 layout), e.g. 'image_token_id'."""
    return SPECIAL_TOKENS["token_ids"][name]


def get_all_custom_tokens() -> list[str]:
    """Return the structural VLA special tokens added to every tokenizer."""
    return [
        SPECIAL_TOKENS["image_token"],
        SPECIAL_TOKENS["action_token"],
        SPECIAL_TOKENS["state_token"],
        SPECIAL_TOKENS["world_video_token"],
    ]


def get_camera_special_tokens() -> list[str]:
    """Return robotics camera start/end boundary tokens in stable order."""
    cam_map: dict[str, list[str]] = SPECIAL_TOKENS.get("camera_tokens", {})
    out: list[str] = []
    for pair in cam_map.values():
        out.extend(pair)
    return out


def camera_boundary_tokens(camera_name: str) -> tuple[str, str]:
    """Return ``(start_token, end_token)`` for ``camera_name`` (fallback: derived tags)."""
    cam_map: dict[str, list[str]] = SPECIAL_TOKENS.get("camera_tokens", {})
    pair = cam_map.get(camera_name)
    if pair and len(pair) == 2:
        return pair[0], pair[1]
    safe = camera_name.strip().lower().replace(" ", "_").replace("-", "_")
    return f"<{safe}_start>", f"<{safe}_end>"


def get_universal_special_tokens(action_token_bins: int = 64) -> list[str]:
    """Return structural VLA tokens, discrete ``<act_k>`` tokens, and camera boundary tokens.

    Camera boundary tokens are intentionally appended **after** ``<act_k>`` so
    ``FIRST_ACTION_TOKEN_ID == 49156`` stays contiguous on cosmo2.
    """
    tokens = list(get_all_custom_tokens())
    if action_token_bins > 0:
        tokens.extend(f"<act_{k}>" for k in range(action_token_bins))
    tokens.extend(get_camera_special_tokens())
    return tokens


def register_universal_special_tokens(
    tokenizer: Any,
    action_token_bins: int = 64,
) -> dict[str, int]:
    """Add all universal VLA + discrete action tokens to ``tokenizer`` if missing.

    Returns ``{token_str: token_id}`` for every token in :func:`get_universal_special_tokens`.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = get_universal_special_tokens(action_token_bins)
    vocab = tokenizer.get_vocab()
    missing = [tok for tok in tokens if tok not in vocab]
    if missing:
        tokenizer.add_special_tokens({"additional_special_tokens": missing})
    ids = tokenizer.convert_tokens_to_ids(tokens)
    return dict(zip(tokens, ids, strict=True))


def sync_config_token_ids(config: Any, tokenizer: Any, action_token_bins: int = 0) -> dict[str, int]:
    """Register universal tokens on ``tokenizer`` and write resolved ids onto ``config``."""
    ids = register_universal_special_tokens(tokenizer, action_token_bins=action_token_bins)
    config.image_token_id = ids[SPECIAL_TOKENS["image_token"]]
    config.action_token_id = ids[SPECIAL_TOKENS["action_token"]]
    config.state_token_id = ids[SPECIAL_TOKENS["state_token"]]
    config.world_video_token_id = ids[SPECIAL_TOKENS["world_video_token"]]
    if action_token_bins > 0 and "<act_0>" in ids:
        config.action_token_first_id = ids["<act_0>"]
    config.vocab_size = len(tokenizer)
    return ids


def get_vocab_size() -> int:
    """Return default vocab size (cosmo2 base + 4 structural tokens)."""
    return SPECIAL_TOKENS["vocab_size_with_custom_tokens"]
