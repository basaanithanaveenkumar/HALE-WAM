"""Expands Section 9.3 sequential models (defaults, stack/loop, sequence blocks) into graphs."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.duplicate_name_error import DuplicateNameError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError
from Navik_VLA.core.nodes.operation_order_validator import OperationOrderValidator
from Navik_VLA.core.nodes.positional_encoding_cache import PositionalEncodingCache
from Navik_VLA.core.registry import BLOCKS, LAYERS

_VAR_EXACT = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_VAR_EMBED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ALLOWED_TOP_KEYS = {"defaults", "vars", "blocks", "models", "losses", "metrics", "vla_model"}
_FORBIDDEN_DEFAULTS = {"dropout", "bias", "eps"}
_ENTRY_META = {
    "name",
    "type",
    "stack",
    "loop",
    "repeat",
    "share_weights",
    "inputs",
    "collect",
    "tie_embeddings",
    "tie_weights_with",
    "positional_encoding",
}
_ENTRY_PASSTHROUGH = (
    "stack",
    "loop",
    "collect",
    "share_weights",
    "tie_embeddings",
    "tie_weights_with",
    "positional_encoding",
)
_MOE_FIELDS = (
    "moe_hid_scale",
    "moe_num_routed_experts",
    "moe_top_k",
    "moe_num_shared_experts",
    "moe_router",
)


class SequentialModelExpander:
    """Compiles ``defaults`` + ``blocks`` + ``models.<name>.sequence`` into Section 9 graphs."""

    def __init__(self) -> None:
        """Initialize validators and metadata containers populated by ``expand``."""
        self.last_derived_norm_positions: dict[str, str] = {}
        self.last_defaults: dict[str, Any] = {}
        self._order_validator = OperationOrderValidator()
        self._pe_cache = PositionalEncodingCache()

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
    def _is_registered_block_alias(b_spec: Mapping[str, Any]) -> bool:
        """Return True when a block definition aliases a registered block or layer type."""
        b_type = b_spec.get("type")
        if not isinstance(b_type, str) or "nodes" in b_spec or "sequence" in b_spec:
            return False
        return b_type in BLOCKS or b_type in LAYERS

    @classmethod
    def _primary_ports(cls, t_name: str, b_defs: Mapping[str, dict[str, Any]]) -> tuple[str, str]:
        """Return the primary ``(input_port, output_port)`` names for a sequence entry type."""
        if t_name in b_defs:
            sp = b_defs[t_name]
            if cls._is_registered_block_alias(sp):
                reg_type = str(sp["type"])
                for reg in (BLOCKS, LAYERS):
                    if reg_type in reg:
                        mod_cls = reg.get(reg_type)
                        ip = getattr(mod_cls, "input_ports", ())
                        op = getattr(mod_cls, "output_ports", ())
                        return (ip[0].name if ip else "inputs"), (op[0].name if op else "tokens")
            return next(iter(sp.get("inputs", {})), "tokens"), next(iter(sp.get("outputs", {})), "tokens")
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                mod_cls = reg.get(t_name)
                ip, op = getattr(mod_cls, "input_ports", ()), getattr(mod_cls, "output_ports", ())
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

    def _translate_transformer_layer(
        self, b_name: str, b_spec: dict[str, Any], defs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Validate and translate a ``transformer_layer`` op spec into ``TransformerBlock`` kwargs."""
        ops = b_spec.get("ops")
        order = b_spec.get("operation_order")
        norm_pos = self._order_validator.validate(
            order, ops, inputs=b_spec.get("inputs"), block_path=f"blocks.{b_name}"
        )
        self.last_derived_norm_positions[b_name] = norm_pos
        attn_op = dict(ops.get("self_attn") or {})
        ffn_op = dict(ops.get("ffn") or {})
        norm_op = dict(ops.get("norm") or {})
        emb_dim = attn_op.get("emb_dim", attn_op.get("model_dim", defs.get("model_dim", 256)))
        translated: dict[str, Any] = {
            "type": "transformer_layer",
            "emb_dim": int(emb_dim),
            "num_heads": int(attn_op.get("num_heads", defs.get("num_heads", 8))),
            "mlp_dim": int(ffn_op.get("mlp_dim", ffn_op.get("hidden_dim", 512))),
            "drop_fact": float(attn_op.get("drop_fact", attn_op.get("dropout", ffn_op.get("dropout", 0.0)))),
            "causal_mask": bool(
                attn_op.get("causal_mask", attn_op.get("is_causal", attn_op.get("causal", False)))
            ),
            "use_moe": bool(ffn_op.get("use_moe", ffn_op.get("type") == "deepseek_moe")),
            "norm_position": norm_pos,
            "norm_eps": float(norm_op.get("eps", 1e-5)),
        }
        for key in _MOE_FIELDS:
            if key in ffn_op:
                translated[key] = ffn_op[key]
        if "num_routed_experts" in ffn_op and "moe_num_routed_experts" not in translated:
            translated["moe_num_routed_experts"] = int(ffn_op["num_routed_experts"])
        if "num_shared_experts" in ffn_op and "moe_num_shared_experts" not in translated:
            translated["moe_num_shared_experts"] = int(ffn_op["num_shared_experts"])
        if "top_k" in ffn_op and "moe_top_k" not in translated:
            translated["moe_top_k"] = int(ffn_op["top_k"])
        if "router" in ffn_op and "moe_router" not in translated:
            router = ffn_op["router"]
            translated["moe_router"] = str(router["type"]) if isinstance(router, Mapping) else str(router)
        if "expert_hidden_dim" in ffn_op and "moe_hid_scale" not in translated and float(emb_dim) > 0:
            translated["moe_hid_scale"] = float(ffn_op["expert_hidden_dim"]) / float(emb_dim)
        if "inputs" in b_spec:
            translated["_inputs"] = b_spec["inputs"]
        if "outputs" in b_spec:
            translated["_outputs"] = b_spec["outputs"]
        return translated

    def _expand_sequence(
        self, m_name: str, mspec: dict[str, Any], b_defs: Mapping[str, dict[str, Any]],
        layer_counts: Mapping[str, tuple[int, int]], defs: Mapping[str, Any] | None = None,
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
            if n_name in nodes:
                raise DuplicateNameError(f"{m_name}: duplicate sequence entry name '{n_name}'.")
            stack_n, loop_n = self._parse_repeat(entry, f"{m_name}.{n_name}")
            in_port, out_port = self._primary_ports(n_type, b_defs)
            raw_in = dict(entry.get("inputs", {}) or {})
            if not raw_in:
                raw_in.setdefault(in_port, prev_out)
            node = {k: v for k, v in entry.items() if k not in _ENTRY_META}
            is_alias = n_type in b_defs and self._is_registered_block_alias(b_defs[n_type])
            if n_type in b_defs and node:
                raise ConfigSchemaError(f"Model '{m_name}.{n_name}': unknown keys {sorted(node)}.")
            if is_alias:
                alias_cfg = {k: v for k, v in b_defs[n_type].items() if not k.startswith("_")}
                node = {**alias_cfg, "inputs": raw_in}
            else:
                node.update({"type": n_type, "inputs": raw_in})
            for key in _ENTRY_PASSTHROUGH:
                if key in entry:
                    node[key] = entry[key]
            nodes[n_name] = node
            if out_port == "tokens" or n_type in b_defs:
                prev_out = f"{n_name}.{out_port}"
            if (bc := layer_counts.get(n_type)) is not None and bc[0] > 0:
                uniq += bc[0] * (stack_n if stack_n is not None else 1)
                eff += bc[1] * (stack_n or loop_n or 1)
        out_spec: dict[str, Any] = {"inputs": m_inputs, "nodes": nodes, "outputs": mspec.get("outputs", {})}
        for key in ("direct_layers", "init"):
            if key in mspec:
                out_spec[key] = mspec[key]
        if defs:
            out_spec["defaults"] = copy.deepcopy(dict(defs))
            if "positional_encoding" in defs:
                out_spec["positional_encoding"] = copy.deepcopy(defs["positional_encoding"])
        if self.last_derived_norm_positions:
            out_spec["derived_norm_positions"] = dict(self.last_derived_norm_positions)
        return out_spec, uniq, eff

    def _expand_blocks(
        self, raw_blocks: Mapping[str, Any], ext: Mapping[str, dict[str, Any]],
        defs: Mapping[str, Any],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[int, int]], list[Mapping[str, Any] | None]]:
        """Expand all block definitions, resolving inheritance, transformer layers, and sequences."""
        merged: dict[str, dict[str, Any]] = dict(ext)
        counts: dict[str, tuple[int, int]] = {}
        op_pes: list[Mapping[str, Any] | None] = []
        for b_name in raw_blocks:
            b_spec = self._resolve_block(b_name, raw_blocks, set())
            if b_spec.get("type") == "transformer_layer" and "operation_order" in b_spec:
                for op_cfg in (b_spec.get("ops") or {}).values():
                    if isinstance(op_cfg, Mapping) and "positional_encoding" in op_cfg:
                        op_pes.append(op_cfg["positional_encoding"])
                merged[b_name] = self._translate_transformer_layer(b_name, b_spec, defs)
                counts[b_name] = (1, 1)  # each transformer_layer block is 1 unique layer
            elif "sequence" in b_spec:
                exp, uniq, eff = self._expand_sequence(b_name, b_spec, merged, counts)
                merged[b_name], counts[b_name] = exp, (uniq, eff)
            elif self._is_registered_block_alias(b_spec):
                merged[b_name] = b_spec
                is_layer = b_spec.get("type") in ("transformer_layer", "dit_block")
                counts[b_name] = (1, 1) if is_layer else (0, 0)
            else:
                merged[b_name] = b_spec
                counts[b_name] = (1, 1) if "nodes" in b_spec else (0, 0)
        return merged, counts, op_pes

    def expand(
        self, raw_spec: dict[str, Any], external_blocks: Mapping[str, dict[str, Any]] | None = None
    ) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
        """Expand sequential YAML into ``(model_name, model_graph_spec, merged_block_defs)``."""
        self.last_derived_norm_positions = {}
        self.last_defaults = {}
        if extra := (set(raw_spec) - _ALLOWED_TOP_KEYS):
            raise ConfigSchemaError(f"Unknown top-level keys: {sorted(extra)}.")
        self._reject_placeholders(raw_spec)
        defs, vars_map = raw_spec.get("defaults", {}) or {}, raw_spec.get("vars", {}) or {}
        if not isinstance(defs, dict) or not isinstance(vars_map, dict):
            raise ConfigSchemaError("'defaults' and 'vars' must be mappings.")
        if bad_defs := sorted(set(defs) & _FORBIDDEN_DEFAULTS):
            raise ConfigSchemaError(f"{bad_defs} cannot be in 'defaults'; set them on each op.")
        self.last_defaults = copy.deepcopy(defs)
        filtered = {k: v for k, v in raw_spec.items() if k not in ("vars", "defaults")}
        resolved = self._substitute(filtered, {**defs, **vars_map})
        merged, counts, op_pes = self._expand_blocks(
            resolved.get("blocks", {}) or {}, external_blocks or {}, defs
        )
        models = resolved.get("models", {})
        if not isinstance(models, dict) or not models:
            raise ConfigSchemaError("Sequential model YAML must declare a non-empty 'models' map.")
        m_name = next(iter(models))
        m_cfg = models[m_name]
        embed_pe = next(
            (e.get("positional_encoding") for e in (m_cfg.get("sequence") or []) if isinstance(e, Mapping) and e.get("positional_encoding") is not None),
            None,
        )
        self._pe_cache.validate_no_mixing(defs.get("positional_encoding"), embed_pe, op_pes, model_path=m_name)
        spec, uniq, eff = self._expand_sequence(m_name, m_cfg, merged, counts, defs=defs)
        if "num_layers" in defs and int(defs["num_layers"]) != uniq:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.num_layers={defs['num_layers']} != {uniq}.")
        if "effective_depth" in defs and int(defs["effective_depth"]) != eff:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.effective_depth={defs['effective_depth']} != {eff}.")
        return m_name, spec, merged
