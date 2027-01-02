"""Builder that loads, validates, and constructs Section 9.3 node-graph models."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn

from Navik_VLA.core.builder import build_from_config
from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.output_contract_error import OutputContractError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.errors.unknown_type_error import UnknownTypeError
from Navik_VLA.core.nodes.graph_module import GraphModule
from Navik_VLA.core.nodes.graph_validator import GraphValidator
from Navik_VLA.core.nodes.sequential_model_expander import SequentialModelExpander
from Navik_VLA.core.nodes.strict_yaml_loader import StrictYamlLoader
from Navik_VLA.core.registry import LOSSES, METRICS

_REF_PREFIXES = ("model.", "batch.", "losses.")
_META_KEYS = {"losses", "metrics", "defaults", "blocks"}
_FLAT_MODEL_KEYS = {
    "type",
    "settings",
    "config",
    "init_kwargs",
    "extra_kwargs",
    "num_layers",
    "num_heads",
    "emb_dim",
    "mlp_dim",
    "hidden_size",
    "dit_hidden_size",
    "dit_depth",
    "vocab_size",
    "img_size",
    "patch_size",
    "p_size",
}


class NodeGraphBuilder:
    """Loads Section 9.3 YAML specs and builds validated models, losses, and metrics."""

    @staticmethod
    def _ensure_registries_loaded() -> None:
        """Import built-in component packages so registries are populated."""
        import Navik_VLA.losses  # noqa: F401
        import Navik_VLA.metrics  # noqa: F401
        import Navik_VLA.nn.blocks  # noqa: F401
        import Navik_VLA.nn.layers  # noqa: F401
        import Navik_VLA.nn.models  # noqa: F401

    @classmethod
    def _collect_refs(cls, value: Any) -> list[str]:
        """Recursively collect ``model.*``, ``batch.*``, and ``losses.*`` reference strings."""
        refs: list[str] = []
        if isinstance(value, str) and value.startswith(_REF_PREFIXES):
            refs.append(value)
        elif isinstance(value, Mapping):
            for item in value.values():
                refs.extend(cls._collect_refs(item))
        elif isinstance(value, (list, tuple)):
            for item in value:
                refs.extend(cls._collect_refs(item))
        return refs

    def _validate_refs(
        self,
        spec: Mapping[str, Any],
        model_outputs: Mapping[str, Any],
        batch_fields: Mapping[str, Any] | None,
        losses_spec: Mapping[str, Any] | None,
        owner: str,
    ) -> set[str]:
        """Validate wiring references and return the set of referenced model output names."""
        read_outputs: set[str] = set()
        for ref in self._collect_refs(spec):
            if ref.startswith("model."):
                port = ref.split(".", 1)[1]
                if port not in model_outputs:
                    raise UnknownReferenceError(f"{owner}: unknown model output '{ref}'.")
                read_outputs.add(port)
            elif ref.startswith("batch.") and batch_fields is not None:
                field = ref.split(".", 1)[1]
                if field not in batch_fields:
                    raise UnknownReferenceError(f"{owner}: unknown batch field '{ref}'.")
            elif ref.startswith("losses."):
                parts = ref.split(".")
                if len(parts) < 2 or losses_spec is None or parts[1] not in losses_spec:
                    raise UnknownReferenceError(f"{owner}: unknown loss reference '{ref}'.")
        return read_outputs

    def _validate_output_contract(
        self,
        model_name: str,
        model_outputs: Mapping[str, Any],
        losses_spec: Mapping[str, Any],
        metrics_spec: Mapping[str, Any],
    ) -> None:
        """Ensure every loss/metric ref is valid and every non-state output has a reader."""
        read_outputs: set[str] = set()
        for name, cfg in losses_spec.items():
            read_outputs |= self._validate_refs(cfg, model_outputs, None, losses_spec, f"losses.{name}")
        for name, cfg in metrics_spec.items():
            read_outputs |= self._validate_refs(cfg, model_outputs, None, losses_spec, f"metrics.{name}")
        non_state = {
            port
            for port, spec in model_outputs.items()
            if not (isinstance(spec, Mapping) and spec.get("kind") == "state")
        }
        unread = non_state - read_outputs
        if unread:
            raise OutputContractError(f"{model_name}: unread model output(s) {sorted(unread)}.")

    @classmethod
    def _reject_placeholders(cls, val: Any, path: str = "config") -> None:
        """Fail fast if unresolved ``<from_code>`` placeholders remain anywhere in config."""
        if isinstance(val, str) and "<from_code>" in val:
            raise ConfigSchemaError(f"{path}: unresolved '<from_code>' placeholder.")
        if isinstance(val, list):
            for idx, item in enumerate(val):
                cls._reject_placeholders(item, f"{path}[{idx}]")
        elif isinstance(val, Mapping):
            for key, item in val.items():
                cls._reject_placeholders(item, f"{path}.{key}")

    @staticmethod
    def _reject_flat_model_config(raw: Mapping[str, Any]) -> None:
        """Reject flat ``type:``/``settings:`` or top-level hyperparameter model configs."""
        models = raw.get("models")
        if isinstance(models, Mapping) and models:
            for m_name, m_cfg in models.items():
                if not isinstance(m_cfg, Mapping):
                    continue
                is_graph = "sequence" in m_cfg or "nodes" in m_cfg
                if not is_graph and (set(m_cfg) & _FLAT_MODEL_KEYS):
                    raise ConfigSchemaError(
                        f"Model '{m_name}': flat hyperparameter model configs are not allowed; "
                        "use Section 9.3 sequential defaults/blocks/sequence format."
                    )
            return
        if "nodes" not in raw and (set(raw) & _FLAT_MODEL_KEYS):
            m_name = str(raw.get("name") or raw.get("type") or "model")
            raise ConfigSchemaError(
                f"Model '{m_name}': flat hyperparameter model configs are not allowed; "
                "use Section 9.3 sequential defaults/blocks/sequence format."
            )

    def load_and_validate(self, yaml_path: str | Path) -> dict[str, Any]:
        """Load and statically validate a Section 9.3 sequential or node-graph YAML file."""
        self._ensure_registries_loaded()
        raw = StrictYamlLoader.load_file(yaml_path)
        self._reject_placeholders(raw)
        self._reject_flat_model_config(raw)
        if SequentialModelExpander.is_sequential_model(raw):
            expander = SequentialModelExpander()
            model_name, model_spec, block_defs = expander.expand(raw)
            defaults = copy.deepcopy(expander.last_defaults)
            derived = dict(expander.last_derived_norm_positions)
            GraphValidator(block_defs).validate(model_spec, "model", model_name)
        else:
            model_name = "model"
            model_spec = {k: v for k, v in raw.items() if k not in _META_KEYS}
            block_defs = dict(raw.get("blocks", {}) or {})
            defaults = copy.deepcopy(raw.get("defaults", {}) or {})
            derived = dict(model_spec.get("derived_norm_positions", {}) or {})
            GraphValidator(block_defs).validate(model_spec, "model", model_name)
        losses_spec = dict(raw.get("losses", {}) or {})
        metrics_spec = dict(raw.get("metrics", {}) or {})
        if losses_spec or metrics_spec:
            self._validate_output_contract(
                model_name, model_spec.get("outputs", {}), losses_spec, metrics_spec
            )
        return {
            "model_name": model_name,
            "model_spec": model_spec,
            "block_defs": block_defs,
            "losses": losses_spec,
            "metrics": metrics_spec,
            "defaults": defaults,
            "derived_norm_positions": derived,
        }

    def build_model(
        self,
        yaml_path_or_spec: str | Path | Mapping[str, Any],
        attach_hooks: bool = True,
    ) -> GraphModule:
        """Instantiate a validated Section 9.3 ``GraphModule`` with optional port hooks."""
        self._ensure_registries_loaded()
        if isinstance(yaml_path_or_spec, (str, Path)):
            resolved = self.load_and_validate(yaml_path_or_spec)
        elif "model_spec" in yaml_path_or_spec and "model_name" in yaml_path_or_spec:
            resolved = dict(yaml_path_or_spec)
        else:
            self._reject_flat_model_config(yaml_path_or_spec)
            if SequentialModelExpander.is_sequential_model(yaml_path_or_spec):
                expander = SequentialModelExpander()
                m_name, m_spec, b_defs = expander.expand(dict(yaml_path_or_spec))
                resolved = {"model_name": m_name, "model_spec": m_spec, "block_defs": b_defs}
            else:
                resolved = {"model_name": "model", "model_spec": dict(yaml_path_or_spec), "block_defs": {}}
        return GraphModule(
            resolved["model_spec"],
            level="model",
            node_path=resolved["model_name"],
            block_defs=resolved.get("block_defs"),
            attach_hooks=attach_hooks,
        )

    def build_losses(
        self,
        losses_spec: Mapping[str, Any],
        model_outputs: Mapping[str, Any],
        batch_fields: Mapping[str, Any],
    ) -> dict[str, nn.Module]:
        """Build registered loss modules wired to declared model outputs and batch fields."""
        self._ensure_registries_loaded()
        built: dict[str, nn.Module] = {}
        for name, cfg in losses_spec.items():
            self._validate_refs(cfg, model_outputs, batch_fields, losses_spec, f"losses.{name}")
            loss_type = str(cfg.get("type", ""))
            if loss_type not in LOSSES:
                raise UnknownTypeError(f"losses.{name}: unknown loss type '{loss_type}'.")
            built[name] = build_from_config(LOSSES, cfg)
        return built

    def build_metrics(
        self,
        metrics_spec: Mapping[str, Any],
        model_outputs: Mapping[str, Any],
        batch_fields: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build registered metric instances wired to declared model outputs and batch fields."""
        self._ensure_registries_loaded()
        built: dict[str, Any] = {}
        for name, cfg in metrics_spec.items():
            self._validate_refs(cfg, model_outputs, batch_fields, None, f"metrics.{name}")
            metric_type = str(cfg.get("type", ""))
            if metric_type not in METRICS:
                raise UnknownTypeError(f"metrics.{name}: unknown metric type '{metric_type}'.")
            built[name] = build_from_config(METRICS, cfg)
        return built
