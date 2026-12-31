"""Expands Section 9.3 sequential models (defaults, stack/loop, sequence blocks) into graphs."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

from Halo_VLA.core.errors.config_schema_error import ConfigSchemaError
from Halo_VLA.core.errors.cycle_error import CycleError
from Halo_VLA.core.errors.unknown_type_error import UnknownTypeError
from Halo_VLA.core.registry import BLOCKS, LAYERS

_VAR_EXACT = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_VAR_EMBED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FORBIDDEN_DEFAULTS = {"dropout", "bias", "eps"}
_ENTRY_META = {"name", "type", "stack", "loop", "repeat", "share_weights", "inputs", "collect"}


class SequentialModelExpander:
    """Compiles ``defaults`` + ``blocks`` + ``models.<name>.sequence`` into Section 9 graphs."""

    @staticmethod
    def is_sequential_model(spec: Mapping[str, Any]) -> bool:
        """Return True when ``spec`` uses the Section 9.3 sequential ``models:`` format."""
        return isinstance(spec, Mapping) and "models" in spec and "nodes" not in spec

    def _reject_placeholders(self, val: Any, path: str = "config") -> None:
        """Fail fast if unresolved ``<from_code>`` placeholders remain anywhere in config."""
        if isinstance(val, str) and "<from_code>" in val:
            raise ConfigSchemaError(f"{path}: unresolved '<from_code>' placeholder.")
        if isinstance(val, list):
            for idx, item in enumerate(val):
                self._reject_placeholders(item, f"{path}[{idx}]")
        elif isinstance(val, dict):
            for key, item in val.items():
                self._reject_placeholders(item, f"{path}.{key}")

    def _get_var(self, name: str, vmap: Mapping[str, Any]) -> Any:
        """Look up a ``${var}`` substitution or raise ``ConfigSchemaError``."""
        if name not in vmap:
            raise ConfigSchemaError(f"Unknown variable '${{{name}}}' in model config.")
        return vmap[name]

    def _substitute(self, val: Any, vmap: Mapping[str, Any]) -> Any:
        """Recursively substitute ``${var}`` references inside mappings, lists, and strings."""
        if isinstance(val, str):
            exact = _VAR_EXACT.match(val)
            if exact is not None:
                return copy.deepcopy(self._get_var(exact.group(1), vmap))
            return _VAR_EMBED.sub(lambda m: str(self._get_var(m.group(1), vmap)), val)
        if isinstance(val, list):
            return [self._substitute(item, vmap) for item in val]
        if isinstance(val, dict):
            return {key: self._substitute(item, vmap) for key, item in val.items()}
        return val

    @staticmethod
    def _apply_dotted(target: dict[str, Any], dotted: str, value: Any) -> None:
        """Apply a dotted key override (e.g. ``'a.b': 1``) onto ``target`` in place."""
        parts, cur = dotted.split("."), target
        for key in parts[:-1]:
            if key not in cur or not isinstance(cur[key], dict):
                cur[key] = {}
            cur = cur[key]
        cur[parts[-1]] = copy.deepcopy(value)

    def _resolve_block(self, name: str, raw: Mapping[str, Any], seen: set[str]) -> dict[str, Any]:
        """Resolve ``base`` + ``overrides`` block inheritance with cycle detection."""
        if name in seen:
            raise CycleError(f"Circular block 'base' inheritance involving '{name}'.")
        if name not in raw:
            raise UnknownTypeError(f"Block '{name}' is not defined in 'blocks'.")
        spec = copy.deepcopy(raw[name])
        if "base" not in spec:
            return dict(spec)
        base_name, overrides = str(spec.pop("base")), spec.pop("overrides", {}) or {}
        if not isinstance(overrides, dict):
            raise ConfigSchemaError(f"Block '{name}': 'overrides' must be a mapping.")
        merged = self._resolve_block(base_name, raw, seen | {name})
        for key, val in overrides.items():
            self._apply_dotted(merged, str(key), val)
        return {**merged, **spec}

    @staticmethod
    def _primary_ports(t_name: str, b_defs: Mapping[str, dict[str, Any]]) -> tuple[str, str]:
        """Return the primary ``(input_port, output_port)`` names for a sequence entry type."""
        if t_name in b_defs:
            sp = b_defs[t_name]
            return next(iter(sp.get("inputs", {})), "tokens"), next(iter(sp.get("outputs", {})), "tokens")
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                cls = reg.get(t_name)
                ip, op = getattr(cls, "input_ports", ()), getattr(cls, "output_ports", ())
                return (ip[0].name if ip else "tokens"), (op[0].name if op else "output")
        raise UnknownTypeError(f"Unknown sequence block/layer type '{t_name}'.")

    @staticmethod
    def _parse_repeat(entry: dict[str, Any], path: str) -> tuple[int | None, int | None]:
        """Validate ``stack``/``loop`` repetition keys and reject bare ``repeat``."""
        if "repeat" in entry:
            raise ConfigSchemaError(f"{path}: bare 'repeat' is disallowed; use 'stack' or 'loop'.")
        if "stack" in entry and "loop" in entry:
            raise ConfigSchemaError(f"{path}: entry cannot set both 'stack' and 'loop'.")
        stack_n, loop_n = entry.get("stack"), entry.get("loop")
        if stack_n is not None and (isinstance(stack_n, bool) or not isinstance(stack_n, int) or stack_n < 1):
            raise ConfigSchemaError(f"{path}: 'stack' must be an integer >= 1.")
        if loop_n is not None and (isinstance(loop_n, bool) or not isinstance(loop_n, int) or loop_n < 1):
            raise ConfigSchemaError(f"{path}: 'loop' must be an integer >= 1.")
        return stack_n, loop_n

    def _expand_sequence(
        self, m_name: str, mspec: dict[str, Any], b_defs: Mapping[str, dict[str, Any]],
        layer_counts: Mapping[str, tuple[int, int]],
    ) -> tuple[dict[str, Any], int, int]:
        """Compile a ``sequence:`` list into a node-graph dict plus ``(unique, effective)`` counts."""
        seq, m_inputs = mspec.get("sequence"), mspec.get("inputs", {})
        if not isinstance(seq, list) or not seq or not isinstance(m_inputs, dict) or not m_inputs:
            raise ConfigSchemaError(f"Model '{m_name}': requires non-empty inputs and sequence.")
        prev_out, nodes, uniq, eff = next(iter(m_inputs)), {}, 0, 0
        for entry in seq:
            if not isinstance(entry, dict) or not {"name", "type"}.issubset(entry):
                raise ConfigSchemaError(f"Model '{m_name}': sequence items need name & type.")
            n_name, n_type = str(entry["name"]), str(entry["type"])
            stack_n, loop_n = self._parse_repeat(entry, f"{m_name}.{n_name}")
            in_port, out_port = self._primary_ports(n_type, b_defs)
            raw_in = dict(entry.get("inputs", {}) or {})
            raw_in.setdefault(in_port, prev_out)
            node = {k: v for k, v in entry.items() if k not in _ENTRY_META}
            if n_type in b_defs and node:
                raise ConfigSchemaError(f"Model '{m_name}.{n_name}': unknown keys {sorted(node)}.")
            node.update({"type": n_type, "inputs": raw_in})
            for key in ("stack", "loop", "collect", "share_weights"):
                if key in entry:
                    node[key] = entry[key]
            nodes[n_name] = node
            if out_port == "tokens" or n_type in b_defs:
                prev_out = f"{n_name}.{out_port}"
            if (bc := layer_counts.get(n_type)) is not None and bc[0] > 0:
                uniq += bc[0] * (stack_n if stack_n is not None else 1)
                eff += bc[1] * (stack_n or loop_n or 1)
        return {"inputs": m_inputs, "nodes": nodes, "outputs": mspec.get("outputs", {})}, uniq, eff

    def _expand_blocks(
        self, raw_blocks: Mapping[str, Any], ext: Mapping[str, dict[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[int, int]]]:
        """Expand all block definitions, resolving inheritance and nested sequences."""
        merged: dict[str, dict[str, Any]] = dict(ext)
        counts: dict[str, tuple[int, int]] = {}
        for b_name in raw_blocks:
            b_spec = self._resolve_block(b_name, raw_blocks, set())
            if "sequence" in b_spec:
                exp, uniq, eff = self._expand_sequence(b_name, b_spec, merged, counts)
                merged[b_name], counts[b_name] = exp, (uniq, eff)
            else:
                merged[b_name] = b_spec
                counts[b_name] = (1, 1) if "nodes" in b_spec else (0, 0)
        return merged, counts

    def expand(
        self, raw_spec: dict[str, Any], external_blocks: Mapping[str, dict[str, Any]] | None = None
    ) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
        """Expand sequential YAML into ``(model_name, model_graph_spec, merged_block_defs)``."""
        if extra := (set(raw_spec) - {"defaults", "vars", "blocks", "models"}):
            raise ConfigSchemaError(f"Unknown top-level keys: {sorted(extra)}.")
        self._reject_placeholders(raw_spec)
        defs, vars_map = raw_spec.get("defaults", {}) or {}, raw_spec.get("vars", {}) or {}
        if not isinstance(defs, dict) or not isinstance(vars_map, dict):
            raise ConfigSchemaError("'defaults' and 'vars' must be mappings.")
        if bad_defs := sorted(set(defs) & _FORBIDDEN_DEFAULTS):
            raise ConfigSchemaError(f"{bad_defs} cannot be in 'defaults'; set them on each op.")
        filtered = {k: v for k, v in raw_spec.items() if k not in ("vars", "defaults")}
        resolved = self._substitute(filtered, {**defs, **vars_map})
        merged, counts = self._expand_blocks(resolved.get("blocks", {}) or {}, external_blocks or {})
        models = resolved.get("models", {})
        if not isinstance(models, dict) or not models:
            raise ConfigSchemaError("Sequential model YAML must declare a non-empty 'models' map.")
        m_name = next(iter(models))
        spec, uniq, eff = self._expand_sequence(m_name, models[m_name], merged, counts)
        if "num_layers" in defs and int(defs["num_layers"]) != uniq:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.num_layers={defs['num_layers']} != {uniq}.")
        if "effective_depth" in defs and int(defs["effective_depth"]) != eff:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.effective_depth={defs['effective_depth']} != {eff}.")
        return m_name, spec, merged
