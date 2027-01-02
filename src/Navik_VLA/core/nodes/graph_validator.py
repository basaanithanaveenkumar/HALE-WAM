"""Static load/build validator for Section 9 YAML block and model node graphs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.dtype_mismatch_error import DTypeMismatchError
from Navik_VLA.core.errors.hierarchy_error import HierarchyError
from Navik_VLA.core.errors.missing_input_error import MissingInputError
from Navik_VLA.core.errors.output_contract_error import OutputContractError
from Navik_VLA.core.errors.shape_mismatch_error import ShapeMismatchError
from Navik_VLA.core.errors.unexpected_input_error import UnexpectedInputError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS, LAYERS, MODELS

_ALLOWED_NODE_KEYS = {
    "inputs",
    "nodes",
    "outputs",
    "direct_layers",
    "bindings",
    "level",
    "init",
    "defaults",
    "derived_norm_positions",
    "positional_encoding",
}


class GraphValidator:
    """Validates hierarchy, ports, references, cycles, and repeat contracts on node YAML."""

    def __init__(self, block_defs: Mapping[str, dict[str, Any]] | None = None) -> None:
        """Store optional YAML-defined block specs for nested resolution."""
        self.block_defs: dict[str, dict[str, Any]] = dict(block_defs or {})

    def _classify_type(self, type_name: str, path: str) -> str:
        """Return ``'block'``, ``'layer'``, or ``'model'`` for a node type."""
        for _attempt in range(2):
            if type_name in self.block_defs or type_name in BLOCKS:
                return "block"
            if type_name in LAYERS:
                return "layer"
            if type_name in MODELS:
                return "model"
            if _attempt == 0:
                import Navik_VLA.nn.blocks  # noqa: F401
                import Navik_VLA.nn.layers  # noqa: F401
                import Navik_VLA.nn.models  # noqa: F401
        raise UnknownTypeError(f"{path}: unknown node type '{type_name}'.")

    def _check_hierarchy(
        self, parent_lvl: str, child_lvl: str, name: str, ctype: str, direct: set[str], path: str
    ) -> None:
        """Enforce legal parent/child nesting across layer, block, and model levels."""
        if parent_lvl == "layer":
            raise HierarchyError(f"{path}: leaf layer cannot contain child '{name}'.")
        if parent_lvl == "block" and child_lvl == "model":
            raise HierarchyError(f"{path}.{name}: block cannot contain model '{ctype}'.")
        if parent_lvl == "model" and child_lvl == "layer" and name not in direct:
            raise HierarchyError(
                f"{path}.{name}: bare layer '{ctype}' requires listing in direct_layers."
            )

    @staticmethod
    def _spec_ports(raw: Mapping[str, Any]) -> tuple[PortSpec, ...]:
        """Convert a YAML port mapping into a tuple of ``PortSpec`` objects."""
        ports: list[PortSpec] = []
        for name, spec in raw.items():
            if not isinstance(spec, Mapping) or "shape" not in spec or "dtype" not in spec:
                continue  # skip kind: state ports without static tensor shape/dtype
            ports.append(
                PortSpec(name, tuple(spec["shape"]), spec["dtype"], bool(spec.get("optional")))
            )
        return tuple(ports)

    @staticmethod
    def _validate_max_sizes(parent_in: Mapping[str, Any], node_path: str) -> None:
        """Ensure any declared ``max_size`` map contains strictly positive integers."""
        for name, spec in parent_in.items():
            if not isinstance(spec, Mapping) or "max_size" not in spec:
                continue
            max_map = spec["max_size"]
            if not isinstance(max_map, Mapping):
                raise ConfigSchemaError(f"{node_path}, input '{name}': 'max_size' must be a mapping.")
            for dim_sym, limit in max_map.items():
                if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                    raise ConfigSchemaError(
                        f"{node_path}, input '{name}': max_size['{dim_sym}'] must be an integer > 0."
                    )

    def _resolve_ports(self, ctype: str, clvl: str) -> tuple[tuple[PortSpec, ...], ...]:
        """Look up declared ``input_ports`` and ``output_ports`` for a node type."""
        if ctype in self.block_defs:
            sp = self.block_defs[ctype]
            return self._spec_ports(sp.get("inputs", {})), self._spec_ports(sp.get("outputs", {}))
        reg = LAYERS if clvl == "layer" else (BLOCKS if clvl == "block" else MODELS)
        cls = reg.get(ctype)
        return tuple(getattr(cls, "input_ports", ())), tuple(getattr(cls, "output_ports", ()))

    def _validate_ref(
        self, ref: str, parent_in: Mapping[str, Any], nodes: Mapping[str, Any],
        node_outs: Mapping[str, Mapping[str, PortSpec]], path: str, port: str,
    ) -> tuple[PortSpec, str | None]:
        """Validate a wiring reference and return ``(source_port_spec, sibling_name_or_None)``."""
        if not isinstance(ref, str) or not ref:
            raise UnknownReferenceError(f"{path}, input '{port}': empty reference.")
        if ref.startswith(("model.", "batch.")):
            raise UnknownReferenceError(f"{path}, '{port}': '{ref}' is loss/metric only.")
        if "." not in ref:
            if ref not in parent_in:
                raise UnknownReferenceError(f"{path}, input '{port}': unknown input '{ref}'.")
            spec = parent_in[ref]
            if isinstance(spec, Mapping) and (spec.get("kind") == "state" or "shape" not in spec):
                return PortSpec(ref, ("...",), "floating", bool(spec.get("optional", False))), None
            return PortSpec(ref, tuple(spec["shape"]), spec["dtype"], bool(spec.get("optional", False))), None
        parts = ref.split(".")
        if len(parts) != 2:
            raise UnknownReferenceError(f"{path}, input '{port}': illegal child path '{ref}'.")
        sib, sib_port = parts
        if sib not in nodes:
            raise UnknownReferenceError(f"{path}, input '{port}': unknown node '{sib}'.")
        outs = node_outs.get(sib, {})
        if outs and sib_port not in outs:
            raise UnknownReferenceError(f"{path}, input '{port}': '{sib}' lacks '{sib_port}'.")
        return outs.get(sib_port) or PortSpec(sib_port, ("...",), "floating"), sib

    @staticmethod
    def _check_compat(src: PortSpec, dst: PortSpec, path: str, port: str, ref: str) -> None:
        """Check static dtype-family and shape compatibility between two ports."""
        if src.dtype != dst.dtype:
            raise DTypeMismatchError(
                f"{path}, input '{port}': expected '{dst.dtype}' from '{ref}', got '{src.dtype}'."
            )
        src_el, dst_el = src.shape[:1] == ("...",), dst.shape[:1] == ("...",)
        bad_rank = (
            len(src.shape) < len(dst.shape) - 1 if (dst_el and not src_el)
            else (len(src.shape) != len(dst.shape) if not (src_el or dst_el) else False)
        )
        dims_bad = any(
            isinstance(s, int) and isinstance(d, int) and s != d
            for s, d in zip(src.shape, dst.shape, strict=False)
        )
        if bad_rank or dims_bad:
            raise ShapeMismatchError(
                f"{path}, input '{port}': expected {list(dst.shape)} "
                f"from '{ref}', got {list(src.shape)}."
            )

    @staticmethod
    def _topo_sort(nodes: Mapping[str, Any], deps: dict[str, set[str]], path: str) -> list[str]:
        """Topologically sort node names, raising ``CycleError`` on any cycle."""
        order, visiting, visited = [], set(), set()

        def _visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise CycleError(f"{path}: cycle detected involving node '{name}'.")
            visiting.add(name)
            for dep in sorted(deps.get(name, set())):
                _visit(dep)
            visiting.remove(name)
            visited.add(name)
            order.append(name)

        for name in nodes:
            _visit(name)
        return order

    def _check_node_inputs(
        self, name: str, cfg: dict[str, Any], in_ports: tuple[PortSpec, ...],
        parent_in: Mapping[str, Any], nodes: Mapping[str, Any],
        node_outs: Mapping[str, Mapping[str, PortSpec]], path: str,
    ) -> tuple[set[str], set[str]]:
        """Validate all wired inputs for a child node and return ``(sibling_deps, used_inputs)``."""
        provided = cfg.get("inputs", {})
        if not isinstance(provided, dict):
            raise ConfigSchemaError(f"{path}.{name}: 'inputs' must be a mapping.")
        dmap, deps, used = {p.name: p for p in in_ports}, set(), set()
        if dmap:
            for key in provided:
                if key not in dmap:
                    raise UnexpectedInputError(f"{path}.{name}, input '{key}': undeclared input.")
            for port in in_ports:
                if not port.optional and port.name not in provided:
                    raise MissingInputError(f"{path}.{name}, input '{port.name}': required.")
        for port_name, ref in provided.items():
            src, sib = self._validate_ref(ref, parent_in, nodes, node_outs, f"{path}.{name}", port_name)
            deps.add(sib) if sib is not None else used.add(ref)
            if port_name in dmap:
                self._check_compat(src, dmap[port_name], f"{path}.{name}", port_name, ref)
        return deps, used

    def _collect_children(
        self, nodes: Mapping[str, Any], level: str, direct: set[str], path: str
    ) -> tuple[dict[str, tuple[PortSpec, ...]], dict[str, dict[str, PortSpec]]]:
        """Resolve and validate child types, hierarchy, and stack/loop/collect specs."""
        in_map: dict[str, tuple[PortSpec, ...]] = {}
        out_map: dict[str, dict[str, PortSpec]] = {}
        for name, cfg in nodes.items():
            if not isinstance(cfg, dict) or "type" not in cfg:
                raise ConfigSchemaError(f"{path}.{name}: node must define 'type'.")
            c_lvl = self._classify_type(str(cfg["type"]), f"{path}.{name}")
            self._check_hierarchy(level, c_lvl, name, str(cfg["type"]), direct, path)
            in_p, out_p = self._resolve_ports(str(cfg["type"]), c_lvl)
            outs = {p.name: p for p in out_p}
            rep = self._validate_repeat(cfg, outs, f"{path}.{name}")
            in_map[name], out_map[name] = in_p, outs
            for ip in (p for p in in_p if rep > 1 and p.name in outs):
                self._check_compat(outs[ip.name], ip, f"{path}.{name}", ip.name, "repeat")
        return in_map, out_map

    @staticmethod
    def _validate_repeat(cfg: dict[str, Any], outs: dict[str, PortSpec], path: str) -> int:
        """Validate ``stack``/``loop``/``collect`` keys and prepend collected repeat dim."""
        s_n, l_n = cfg.get("stack"), cfg.get("loop")
        if s_n is not None and l_n is not None:
            raise ConfigSchemaError(f"{path}: cannot set both 'stack' and 'loop'.")
        rep = int(s_n if s_n is not None else (l_n if l_n is not None else cfg.get("repeat", 1)))
        raw_col = cfg.get("collect")
        if rep < 1 or (raw_col is not None and not isinstance(raw_col, list)):
            raise ConfigSchemaError(f"{path}: bad 'stack'/'loop' or 'collect' value.")
        if raw_col and rep <= 1:
            raise ConfigSchemaError(f"{path}: 'collect' requires stack/loop > 1.")
        for col in raw_col or []:
            if col not in outs:
                raise UnknownReferenceError(f"{path}: collect port '{col}' missing.")
            p = outs[col]
            outs[col] = PortSpec(col, (rep, *p.shape), p.dtype, p.optional)
        return rep

    def validate(self, spec: dict[str, Any], level: str, node_path: str) -> list[str]:
        """Validate a block or model YAML spec and return topological child execution order."""
        if extra := (set(spec) - _ALLOWED_NODE_KEYS):
            raise ConfigSchemaError(f"{node_path}: unknown keys {sorted(extra)}.")
        parent_in, nodes = spec.get("inputs", {}), spec.get("nodes", {})
        self._validate_max_sizes(parent_in, node_path)
        if not isinstance(nodes, dict) or not nodes:
            raise ConfigSchemaError(f"{node_path}: 'nodes' must be a non-empty mapping.")
        in_map, out_map = self._collect_children(nodes, level, set(spec.get("direct_layers", [])), node_path)
        deps, used = {}, set()
        for name, cfg in nodes.items():
            deps[name], u = self._check_node_inputs(name, cfg, in_map[name], parent_in, nodes, out_map, node_path)
            used |= u
        order = self._topo_sort(nodes, deps, node_path)
        unused = {
            k for k in (set(parent_in) - used)
            if not (isinstance(parent_in[k], Mapping) and (parent_in[k].get("kind") == "state" or parent_in[k].get("optional")))
        }
        if unused:
            raise MissingInputError(f"{node_path}: unused parent input(s) {sorted(unused)}.")
        raw_outputs = spec.get("outputs")
        if not isinstance(raw_outputs, dict) or not raw_outputs:
            raise OutputContractError(f"{node_path}: must declare at least one output.")
        for on, oc in raw_outputs.items():
            if not isinstance(oc, dict) or "from" not in oc:
                raise OutputContractError(f"{node_path}: output '{on}' missing 'from'.")
            sp, _ = self._validate_ref(oc["from"], parent_in, nodes, out_map, node_path, on)
            if "shape" in oc and "dtype" in oc:
                self._check_compat(sp, PortSpec(on, tuple(oc["shape"]), oc["dtype"]), node_path, on, oc["from"])
        return order
