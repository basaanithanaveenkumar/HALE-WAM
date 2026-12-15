"""Set ``HaloVLMConfig`` fields by name: YAML architecture keys and ``--model_option KEY=VALUE``."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from Halo_VLA.config.model_config import HaloVLMConfig
from Halo_VLA.exceptions import HaloVLAConfigError

_FIELDS = {f.name: str(f.type) for f in dataclasses.fields(HaloVLMConfig)}


def _parse(kind: str, raw: str) -> Any:
    """``raw`` typed by the dataclass annotation ``kind`` (``"int | None"``, ``"tuple[int, ...]"`` ...)."""
    # Convert a command-line string to the type of the config field.
    if raw.lower() in ("none", "null"):
        return None
    if kind.startswith(("tuple", "list")):
        items = [x.strip() for x in raw.strip("[]()").split(",") if x.strip()]
        item_kind = "int" if "int" in kind else "str"
        return [_parse(item_kind, x) for x in items]
    if kind.startswith("dict"):
        return json.loads(raw)
    if kind.startswith("bool"):
        if raw.lower() not in ("1", "0", "true", "false", "yes", "no"):
            raise HaloVLAConfigError(f"expected a boolean, got {raw!r}")
        return raw.lower() in ("1", "true", "yes")
    if kind.startswith("int"):
        return int(raw)
    if kind.startswith("float"):
        return float(raw)
    return raw


def parse_model_options(items: list[str] | None) -> dict[str, Any]:
    """``["emb_dim=256", "use_moe=false"]`` -> typed ``{field: value}`` for :class:`HaloVLMConfig`."""
    out: dict[str, Any] = {}
    # Each item is KEY=VALUE and KEY must be a config field.
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or key not in _FIELDS:
            raise HaloVLAConfigError(f"bad model option {item!r}; use KEY=VALUE with KEY a HaloVLMConfig field")
        out[key] = _parse(_FIELDS[key], raw)
    return out


def apply_model_overrides(config: HaloVLMConfig, overrides: dict[str, Any]) -> HaloVLMConfig:
    """Set ``overrides`` on ``config`` (lists become tuples for tuple fields) and re-validate it."""
    # 1. Reject unknown names. 2. Set the values. 3. Re-run the config's own validation.
    unknown = set(overrides) - set(_FIELDS)
    if unknown:
        raise HaloVLAConfigError(f"unknown HaloVLMConfig fields: {sorted(unknown)}")
    for key, value in overrides.items():
        if _FIELDS[key].startswith("tuple") and value is not None:
            value = tuple(value)
        setattr(config, key, value)
    config.__post_init__()
    return config


_OVERRIDE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Vision / Lifting", ("img_size", "vision_", "lifting_", "proj_", "qformer_", "gated_xattn_", "omni_")),
    ("LLM / Backbone", ("emb_dim", "pos_encoding", "rope_", "max_position_", "gradient_checkpointing", "use_mo", "dec_", "moe_", "llm_")),
    ("Action / Flow", ("state_", "action_", "flow_")),
    ("World Model / DiT", ("enable_visual_dit", "dit_", "meanflow_", "ego_motion_", "depth_", "normal_", "optical_flow_", "world_model_", "consistency_", "rgb_", "geometry_")),
)


def _group_for_key(key: str) -> str:
    for group_name, prefixes in _OVERRIDE_GROUPS:
        if any(key == p or key.startswith(p) for p in prefixes):
            return group_name
    return "Other"


def format_model_overrides_summary(overrides: dict[str, Any]) -> str:
    """Format model config overrides as grouped, human-readable lines."""
    grouped: dict[str, list[tuple[str, Any]]] = {}
    for key in sorted(overrides):
        grouped.setdefault(_group_for_key(key), []).append((key, overrides[key]))

    lines: list[str] = []
    ordered_names = [name for name, _ in _OVERRIDE_GROUPS] + ["Other"]
    for name in ordered_names:
        items = grouped.get(name)
        if not items:
            continue
        pairs = ", ".join(f"{k}={v!r}" for k, v in items)
        lines.append(f"  [{name}] {pairs}")
    return "\n".join(lines)
