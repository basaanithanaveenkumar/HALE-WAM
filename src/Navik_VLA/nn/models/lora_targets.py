"""LLaMA-Factory style LoRA target resolution (``all``, presets, CSV, or module lists)."""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn

from Navik_VLA.core.exceptions import NavikVLAConfigError

#: Excluded output heads when discovering all linear layers (managed by ``lora_train_embeddings``).
_EXCLUDED_LINEAR_LEAVES: frozenset[str] = frozenset({"lm_head", "embed_tokens", "wte", "shared"})

#: LLaMA-Factory compatible named presets.
LORA_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"),
}


def discover_all_linear_modules(model: nn.Module) -> list[str]:
    """Find all unique ``nn.Linear`` leaf module names in ``model``, excluding output heads.

    Matches LLaMA-Factory's ``find_all_linear_modules`` convention so ``lora_target: all``
    adapts attention, gated MLP, and hybrid convolution projections across any LLM family.
    """
    names: set[str] = set()
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf in _EXCLUDED_LINEAR_LEAVES:
            continue
        names.add(leaf)
    return sorted(names)


def resolve_lora_target_modules(
    targets: str | Sequence[str] | None,
    *,
    model: nn.Module | None = None,
    default_targets: Sequence[str] | None = None,
) -> list[str] | None:
    """Normalize LLaMA-Factory ``lora_target`` options into a concrete PEFT module list.

    Supported choices:
    - ``None`` or ``"default"``: falls back to ``default_targets`` (the LLM family's registered list).
    - ``"all"`` or ``"all-linear"``: discovers every ``nn.Linear`` leaf name in ``model``.
    - ``"attention"`` / ``"attn"`` / ``"mlp"``: standard projection presets.
    - Comma-separated string (``"q_proj,v_proj"``) or explicit ``Sequence[str]``.
    """
    if targets is None:
        return list(default_targets) if default_targets else None

    if isinstance(targets, str):
        cleaned = targets.strip()
        if not cleaned:
            raise NavikVLAConfigError("lora_target string must not be empty")
        lowered = cleaned.lower()
        if lowered == "default":
            return list(default_targets) if default_targets else None
        if lowered in ("all", "all-linear"):
            if model is None:
                raise NavikVLAConfigError("lora_target='all' requires a loaded LLM module to inspect")
            found = discover_all_linear_modules(model)
            if not found:
                raise NavikVLAConfigError("lora_target='all' found no nn.Linear layers in backbone")
            return found
        if lowered in LORA_TARGET_PRESETS:
            return list(LORA_TARGET_PRESETS[lowered])
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if not parts:
            raise NavikVLAConfigError(f"invalid lora_target specification: {targets!r}")
        return parts

    items = [str(item).strip() for item in targets if str(item).strip()]
    if not items:
        raise NavikVLAConfigError("lora_target sequence must not be empty")
    if len(items) == 1 and items[0].lower() in ("all", "all-linear", "default", *LORA_TARGET_PRESETS):
        return resolve_lora_target_modules(items[0], model=model, default_targets=default_targets)
    return items
