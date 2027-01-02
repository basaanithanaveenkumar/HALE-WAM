"""Set ``NavikVLMConfig`` fields by name: YAML architecture keys and ``--model_option KEY=VALUE``."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import yaml

from Navik_VLA.core.config.model_config import NavikVLMConfig
from Navik_VLA.core.exceptions import NavikVLAConfigError

_FIELDS = {f.name: str(f.type) for f in dataclasses.fields(NavikVLMConfig)}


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
            raise NavikVLAConfigError(f"expected a boolean, got {raw!r}")
        return raw.lower() in ("1", "true", "yes")
    if kind.startswith("int"):
        return int(raw)
    if kind.startswith("float"):
        return float(raw)
    return raw


def parse_model_options(items: list[str] | None) -> dict[str, Any]:
    """``["emb_dim=256", "use_moe=false"]`` -> typed ``{field: value}`` for :class:`NavikVLMConfig`."""
    out: dict[str, Any] = {}
    # Each item is KEY=VALUE and KEY must be a config field.
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or key not in _FIELDS:
            raise NavikVLAConfigError(f"bad model option {item!r}; use KEY=VALUE with KEY a NavikVLMConfig field")
        out[key] = _parse(_FIELDS[key], raw)
    return out


def apply_model_overrides(config: NavikVLMConfig, overrides: dict[str, Any]) -> NavikVLMConfig:
    """Set ``overrides`` on ``config`` (lists become tuples for tuple fields) and re-validate it."""
    # 1. Reject unknown names. 2. Set the values. 3. Re-run the config's own validation.
    unknown = set(overrides) - set(_FIELDS)
    if unknown:
        raise NavikVLAConfigError(f"unknown NavikVLMConfig fields: {sorted(unknown)}")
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
    ("World Model / DiT", ("enable_visual_dit", "dit_", "meanflow_", "ego_motion_", "depth_", "normal_", "optical_flow_", "world_model_", "consistency_", "rgb_", "geometry_", "dino_")),
)


def _group_for_key(key: str) -> str:
    for group_name, prefixes in _OVERRIDE_GROUPS:
        if any(key == p or key.startswith(p) for p in prefixes):
            return group_name
    return "Other"


def _yaml_safe(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, list):
        return [_yaml_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _yaml_safe(v) for k, v in value.items()}
    return value


def format_model_overrides_summary(overrides: dict[str, Any]) -> str:
    """Format model config overrides as grouped YAML."""
    grouped: dict[str, dict[str, Any]] = {}
    for key in sorted(overrides):
        grouped.setdefault(_group_for_key(key), {})[key] = _yaml_safe(overrides[key])

    ordered_names = [name for name, _ in _OVERRIDE_GROUPS] + ["Other"]
    ordered = {name: grouped[name] for name in ordered_names if name in grouped}
    if not ordered:
        return "{}"
    return yaml.safe_dump(ordered, sort_keys=False, default_flow_style=False).rstrip()
