"""PyTorch module executing a validated Section 9 YAML block or model node graph."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from Halo_VLA.core.builder import build_from_config
from Halo_VLA.core.errors.unexpected_input_error import UnexpectedInputError
from Halo_VLA.core.errors.unknown_type_error import UnknownTypeError
from Halo_VLA.core.nodes.graph_validator import GraphValidator
from Halo_VLA.core.ports.port_spec import PortSpec
from Halo_VLA.core.ports.port_validator import PortValidator
from Halo_VLA.core.registry import BLOCKS, LAYERS, MODELS

_RESERVED = {"type", "inputs", "stack", "loop", "repeat", "share_weights", "collect"}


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
        self.exec_order = GraphValidator(self.block_defs).validate(spec, level, node_path)
        self.nodes_cfg: dict[str, Any] = spec["nodes"]
        self.outputs_cfg: dict[str, Any] = spec.get("outputs", {})
        self.input_ports = self._parse_ports(spec.get("inputs", {}))
        self.output_ports = self._parse_ports(self.outputs_cfg)
        self._build_children(attach_hooks)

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
        self,
        mod: nn.Module,
        in_p: tuple[PortSpec, ...],
        out_p: tuple[PortSpec, ...],
        child_path: str,
        attach_hooks: bool,
    ) -> None:
        """Attach zero-sync PortValidator forward hooks when enabled and ports exist."""
        if attach_hooks and (in_p or out_p):
            handles = PortValidator.attach_hooks(mod, in_p, out_p, child_path)
            self._port_hook_handles.extend(handles)

    def _instantiate_one(
        self, cfg: dict[str, Any], child_path: str, attach_hooks: bool
    ) -> nn.Module:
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
            self._maybe_attach_hooks(
                sub_mod, sub_mod.input_ports, sub_mod.output_ports, child_path, attach_hooks
            )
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
            port_name = out_ports[0].name if out_ports else "output"
            env[f"{node_name}.{port_name}"] = raw
        elif isinstance(raw, Mapping) and len(out_ports) == 1 and raw and all(
            isinstance(k, int) for k in raw
        ):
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
                f"{self.node_path}: got {len(args)} positional inputs, "
                f"expected <= {len(input_names)}."
            )
        for name, val in zip(input_names, args, strict=False):
            if name in env:
                raise UnexpectedInputError(f"{self.node_path}, input '{name}': passed twice.")
            env[name] = val
        return env

    def _run_node(self, name: str, env: dict[str, Any]) -> None:
        """Execute one node (single, stacked, or looped) and optionally collect outputs."""
        cfg = self.nodes_cfg[name]
        child = getattr(self, name)
        call_kw = {port: env[ref] for port, ref in cfg.get("inputs", {}).items()}
        if not isinstance(child, nn.ModuleList) and cfg.get("loop") is None:
            raw = child(**call_kw)
            self._store_outputs(name, child, raw, env)
            return
        iters = child if isinstance(child, nn.ModuleList) else [child] * int(cfg["loop"])
        collected: dict[str, list[Tensor]] = {p: [] for p in (cfg.get("collect") or ())}
        for sub in iters:
            raw = sub(**call_kw)
            self._store_outputs(name, sub, raw, env)
            for port in collected:
                collected[port].append(env[f"{name}.{port}"])
            next_kw = {k: env.get(f"{name}.{k}", v) for k, v in call_kw.items()}
            out_ports = tuple(getattr(sub, "output_ports", ()))
            if len(call_kw) == 1 and len(out_ports) == 1:
                in_key = next(iter(call_kw))
                out_key = out_ports[0].name
                if in_key != out_key and f"{name}.{out_key}" in env:
                    next_kw[in_key] = env[f"{name}.{out_key}"]
            call_kw = next_kw
        for port, values in collected.items():
            env[f"{name}.{port}"] = torch.stack(values, dim=0)  # [N, ...]

    def forward(self, *args: Any, **inputs: Any) -> dict[str, Any]:
        """Execute validated node graph in topological order and return declared outputs."""
        env = self._bind_call_inputs(args, inputs)
        for name in self.exec_order:
            self._run_node(name, env)
        return {name: env[out["from"]] for name, out in self.outputs_cfg.items()}
