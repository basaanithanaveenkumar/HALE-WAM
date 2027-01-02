"""PyTorch module executing a validated Section 9 YAML block or model node graph."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from Navik_VLA.core.builder import build_from_config
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.errors.unexpected_input_error import UnexpectedInputError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError
from Navik_VLA.core.nodes.graph_validator import GraphValidator
from Navik_VLA.core.nodes.positional_encoding_cache import PositionalEncodingCache
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.ports.port_validator import PortValidator
from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS

_RESERVED = {
    "type",
    "inputs",
    "stack",
    "loop",
    "repeat",
    "share_weights",
    "collect",
    "tie_embeddings",
    "tie_weights_with",
    "positional_encoding",
}


class GraphModule(nn.Module):
    """Builds and runs a Section 9 block/model YAML spec preserving attribute-matched keys."""

    def __init__(
        self,
        spec: dict[str, Any],
        level: str = "model",
        node_path: str = "model",
        block_defs: Mapping[str, dict[str, Any]] | None = None,
        attach_hooks: bool = True,
    ) -> None:
        """Validate ``spec``, instantiate child modules in topological order, and attach hooks."""
        super().__init__()
        self.spec = spec
        self.level = level
        self.node_path = node_path
        self.block_defs: dict[str, dict[str, Any]] = dict(block_defs or {})
        self._port_hook_handles: list[Any] = []
        self._pe_cache = PositionalEncodingCache()
        self._default_pe_cfg: Mapping[str, Any] | None = spec.get("positional_encoding") or (
            (spec.get("defaults") or {}).get("positional_encoding")
            if isinstance(spec.get("defaults"), Mapping)
            else None
        )
        self.exec_order = GraphValidator(self.block_defs).validate(spec, level, node_path)
        self.nodes_cfg: dict[str, Any] = spec["nodes"]
        self.outputs_cfg: dict[str, Any] = spec.get("outputs", {})
        self.input_ports = self._parse_ports(spec.get("inputs", {}))
        self.output_ports = self._parse_ports(self.outputs_cfg)
        self._build_children(attach_hooks)
        self._apply_init()
        self._apply_weight_tying()

    @staticmethod
    def _parse_ports(raw: Mapping[str, Any]) -> tuple[PortSpec, ...]:
        """Build ``PortSpec`` tuple from entries that declare both ``shape`` and ``dtype``."""
        ports: list[PortSpec] = []
        for name, cfg in raw.items():
            if isinstance(cfg, Mapping) and "shape" in cfg and "dtype" in cfg:
                ports.append(
                    PortSpec(name, tuple(cfg["shape"]), cfg["dtype"], bool(cfg.get("optional", False)))
                )
        return tuple(ports)

    def _maybe_attach_hooks(
        self, mod: nn.Module, in_p: tuple[PortSpec, ...], out_p: tuple[PortSpec, ...],
        child_path: str, attach_hooks: bool,
    ) -> None:
        """Attach zero-sync PortValidator forward hooks when enabled and ports exist."""
        if attach_hooks and (in_p or out_p):
            self._port_hook_handles.extend(PortValidator.attach_hooks(mod, in_p, out_p, child_path))

    def _instantiate_one(self, cfg: dict[str, Any], child_path: str, attach_hooks: bool) -> nn.Module:
        """Instantiate one nested block spec or registered component via ``build_from_config``."""
        type_name = str(cfg["type"])
        kwargs = {k: v for k, v in cfg.items() if k not in _RESERVED}
        if type_name in self.block_defs:
            sub_mod = GraphModule(
                self.block_defs[type_name],
                level="block",
                node_path=child_path,
                block_defs=self.block_defs,
                attach_hooks=attach_hooks,
            )
            self._maybe_attach_hooks(sub_mod, sub_mod.input_ports, sub_mod.output_ports, child_path, attach_hooks)
            return sub_mod
        for reg in (BLOCKS, LAYERS, MODELS):
            if type_name in reg:
                mod = build_from_config(reg, {"type": type_name, **kwargs})
                in_p = tuple(getattr(mod, "input_ports", ()))
                out_p = tuple(getattr(mod, "output_ports", ()))
                self._maybe_attach_hooks(mod, in_p, out_p, child_path, attach_hooks)
                return mod
        raise UnknownTypeError(f"{child_path}: unknown node type '{type_name}'.")

    def _build_children(self, attach_hooks: bool) -> None:
        """Attach each child module (single, stacked ModuleList, or looped) by attribute name."""
        for name in self.exec_order:
            cfg = self.nodes_cfg[name]
            loop_n = cfg.get("loop")
            repeat = int(cfg.get("stack") or cfg.get("repeat", 1))
            child_path = f"{self.node_path}.{name}"
            if loop_n is not None or repeat <= 1:
                child: nn.Module = self._instantiate_one(cfg, child_path, attach_hooks)
            elif bool(cfg.get("share_weights", False)):
                shared = self._instantiate_one(cfg, child_path, attach_hooks)
                child = nn.ModuleList([shared] * repeat)
            else:
                child = nn.ModuleList(
                    [self._instantiate_one(cfg, f"{child_path}.{i}", attach_hooks) for i in range(repeat)]
                )
            self.add_module(name, child)  # preserves attribute-matched state_dict keys

    def _apply_init(self) -> None:
        """Apply optional model-level parameter initialization (``normal`` or ``xavier_uniform``)."""
        init_cfg = self.spec.get("init")
        if not isinstance(init_cfg, Mapping):
            return
        init_type = str(init_cfg.get("type", "")).lower()
        std = float(init_cfg.get("std", 0.02))
        for mod in self.modules():
            if not isinstance(mod, (nn.Linear, nn.Embedding)):
                continue
            if init_type == "normal":
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif init_type == "xavier_uniform":
                nn.init.xavier_uniform_(mod.weight)
            if isinstance(mod, nn.Linear) and mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def _apply_weight_tying(self) -> None:
        """Tie ``.weight`` tensors when nodes declare ``tie_weights_with`` or ``tie_embeddings``."""
        for name in self.exec_order:
            cfg = self.nodes_cfg[name]
            target_name = cfg.get("tie_weights_with") or (
                cfg.get("tie_embeddings") if isinstance(cfg.get("tie_embeddings"), str) else None
            )
            if not target_name or not hasattr(self, str(target_name)):
                continue
            child = getattr(self, name)
            target = getattr(self, str(target_name))
            if hasattr(child, "weight") and hasattr(target, "weight"):
                child.weight = target.weight  # share parameter storage

    def detach_port_hooks(self) -> int:
        """Remove all attached PortValidator forward pre/post hooks across nested graphs."""
        removed = 0
        for mod in self.modules():
            if isinstance(mod, GraphModule) and mod._port_hook_handles:
                for handle in mod._port_hook_handles:
                    handle.remove()
                removed += len(mod._port_hook_handles)
                mod._port_hook_handles.clear()
        return removed

    @staticmethod
    def _store_outputs(node_name: str, mod: nn.Module, raw: Any, env: dict[str, Any]) -> None:
        """Store a child module's raw output into the execution environment dict."""
        out_ports: tuple[PortSpec, ...] = tuple(getattr(mod, "output_ports", ()))
        if isinstance(raw, Tensor):
            env[f"{node_name}.{out_ports[0].name if out_ports else 'output'}"] = raw
        elif isinstance(raw, Mapping) and len(out_ports) == 1 and raw and all(isinstance(k, int) for k in raw):
            env[f"{node_name}.{out_ports[0].name}"] = raw
        elif isinstance(raw, Mapping):
            for key, val in raw.items():
                env[f"{node_name}.{key}"] = val
        elif isinstance(raw, tuple) and out_ports:
            for port, val in zip(out_ports, raw, strict=True):
                env[f"{node_name}.{port.name}"] = val

    def _bind_call_inputs(self, args: tuple[Any, ...], inputs: dict[str, Any]) -> dict[str, Any]:
        """Bind positional and keyword call arguments to declared parent input names."""
        env = dict(inputs)
        input_names = list(self.spec.get("inputs", {}).keys())
        if len(args) > len(input_names):
            raise UnexpectedInputError(
                f"{self.node_path}: got {len(args)} positional inputs, expected <= {len(input_names)}."
            )
        for name, val in zip(input_names, args, strict=False):
            if name in env:
                raise UnexpectedInputError(f"{self.node_path}, input '{name}': passed twice.")
            env[name] = val
        return env

    def _check_max_sizes(self, env: dict[str, Any]) -> None:
        """Raise ``ShapeMismatchError`` if any input tensor exceeds its declared ``max_size``."""
        for in_name, in_spec in self.spec.get("inputs", {}).items():
            if not isinstance(in_spec, Mapping) or "max_size" not in in_spec:
                continue
            tensor = env.get(in_name)
            if not isinstance(tensor, Tensor):
                continue
            shape = in_spec.get("shape", ())
            max_map = in_spec["max_size"]
            for sym, actual in zip(shape, tensor.shape, strict=False):
                if isinstance(sym, str) and sym in max_map and actual > int(max_map[sym]):
                    raise ShapeMismatchError(
                        f"{self.node_path}, input '{in_name}': dim '{sym}' max_size={max_map[sym]}, "
                        f"got {actual}."
                    )

    def _maybe_inject_positional(self, sub: nn.Module, cfg: dict[str, Any], call_kw: dict[str, Any]) -> None:
        """Supply the cached default relative positional encoding if ``sub`` accepts ``positional``."""
        if self._default_pe_cfg is None or call_kw.get("positional") is not None:
            return
        if "positional" not in inspect.signature(sub.forward).parameters:
            return
        head_dim = getattr(getattr(sub, "attn", None), "head_size", None)
        if head_dim is None and "emb_dim" in cfg and "num_heads" in cfg:
            head_dim = int(cfg["emb_dim"]) // int(cfg["num_heads"])
        if head_dim is not None:
            pe = self._pe_cache.get_or_create(self._default_pe_cfg, int(head_dim))
            if pe is not None:
                call_kw["positional"] = pe

    def _run_node(self, name: str, env: dict[str, Any]) -> None:
        """Execute one node (single, stacked, or looped) and optionally collect outputs."""
        cfg = self.nodes_cfg[name]
        child = getattr(self, name)
        parent_in = self.spec.get("inputs", {})
        call_kw: dict[str, Any] = {}
        for port, ref in cfg.get("inputs", {}).items():
            if ref in env:
                call_kw[port] = env[ref]
            elif isinstance(parent_in.get(ref), Mapping) and parent_in[ref].get("optional", False):
                call_kw[port] = None
            else:
                call_kw[port] = env[ref]
        if not isinstance(child, nn.ModuleList) and cfg.get("loop") is None:
            self._maybe_inject_positional(child, cfg, call_kw)
            self._store_outputs(name, child, child(**call_kw), env)
            return
        iters = child if isinstance(child, nn.ModuleList) else [child] * int(cfg["loop"])
        collected: dict[str, list[Tensor]] = {p: [] for p in (cfg.get("collect") or ())}
        for sub in iters:
            self._maybe_inject_positional(sub, cfg, call_kw)
            self._store_outputs(name, sub, sub(**call_kw), env)
            for port in collected:
                collected[port].append(env[f"{name}.{port}"])
            next_kw = {k: env.get(f"{name}.{k}", v) for k, v in call_kw.items()}
            out_ports = tuple(getattr(sub, "output_ports", ()))
            if not any(f"{name}.{k}" in env for k in call_kw) and out_ports:
                in_ports = tuple(getattr(sub, "input_ports", ()))
                primary_in = in_ports[0].name if in_ports else next(iter(call_kw))
                primary_out = out_ports[0].name
                if primary_in in next_kw and f"{name}.{primary_out}" in env:
                    next_kw[primary_in] = env[f"{name}.{primary_out}"]
            call_kw = next_kw
        for port, values in collected.items():
            env[f"{name}.{port}"] = torch.stack(values, dim=0)  # [N, ...]

    def forward(self, *args: Any, **inputs: Any) -> dict[str, Any]:
        """Execute validated node graph in topological order and return declared outputs."""
        env = self._bind_call_inputs(args, inputs)
        self._check_max_sizes(env)
        for name in self.exec_order:
            self._run_node(name, env)
        return {name: env[out["from"]] for name, out in self.outputs_cfg.items()}
