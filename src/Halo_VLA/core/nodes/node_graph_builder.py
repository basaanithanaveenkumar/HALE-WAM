"""Builder that loads, validates, and constructs Section 9.3 node-graph models."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch.nn as nn

from Halo_VLA.core.builder import build_from_config
from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.errors.config_schema_error import ConfigSchemaError
from Halo_VLA.core.errors.output_contract_error import OutputContractError
from Halo_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Halo_VLA.core.errors.unknown_type_error import UnknownTypeError
from Halo_VLA.core.nodes.graph_module import GraphModule
from Halo_VLA.core.nodes.graph_validator import GraphValidator
from Halo_VLA.core.nodes.model_contract_attacher import ModelContractAttacher
from Halo_VLA.core.nodes.sequential_model_expander import SequentialModelExpander
from Halo_VLA.core.nodes.strict_yaml_loader import StrictYamlLoader
from Halo_VLA.core.registry import LOSSES, METRICS, MODELS

_REF_PREFIXES = ("model.", "batch.", "losses.")
_META_KEYS = {"losses", "metrics", "defaults", "blocks"}


class NodeGraphBuilder:
    """Loads Section 9.3 YAML specs and builds validated models, losses, and metrics."""

    @staticmethod
    def _ensure_registries_loaded() -> None:
        """Import built-in component packages so registries are populated."""
        import Halo_VLA.losses  # noqa: F401
        import Halo_VLA.metrics  # noqa: F401
        import Halo_VLA.nn.blocks  # noqa: F401
        import Halo_VLA.nn.layers  # noqa: F401
        import Halo_VLA.nn.models  # noqa: F401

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
    def _is_registered_model_doc(raw: Mapping[str, Any]) -> bool:
        """Return True when ``raw.models.<name>`` declares a registered ``type:`` model."""
        models = raw.get("models")
        if not isinstance(models, Mapping) or not models:
            return False
        m_cfg = next(iter(models.values()))
        return (
            isinstance(m_cfg, Mapping)
            and "type" in m_cfg
            and "sequence" not in m_cfg
            and "nodes" not in m_cfg
        )

    @staticmethod
    def _validate_registered_model(m_name: str, m_spec: Mapping[str, Any]) -> None:
        """Validate ``type``, ``inputs``, and ``outputs`` for a registered composite model."""
        m_type = str(m_spec.get("type", ""))
        if m_type not in MODELS:
            raise UnknownTypeError(f"models.{m_name}: unknown model type '{m_type}'.")
        inputs, outputs = m_spec.get("inputs"), m_spec.get("outputs")
        if not isinstance(inputs, Mapping) or not inputs:
            raise ConfigSchemaError(f"models.{m_name}: requires a non-empty 'inputs' mapping.")
        if not isinstance(outputs, Mapping) or not outputs:
            raise ConfigSchemaError(f"models.{m_name}: requires a non-empty 'outputs' mapping.")

    @staticmethod
    def _build_registered_model(
        model_name: str, model_spec: Mapping[str, Any], attach_hooks: bool
    ) -> nn.Module:
        """Instantiate a registered composite model and optionally attach port hooks."""
        m_type = str(model_spec["type"])
        if m_type not in MODELS:
            raise UnknownTypeError(f"models.{model_name}: unknown model type '{m_type}'.")
        cls = MODELS.get(m_type)
        settings = dict(model_spec.get("settings") or model_spec.get("config") or {})
        extra = dict(model_spec.get("init_kwargs") or model_spec.get("extra_kwargs") or {})
        if isinstance(settings.get("world_model_targets"), list):
            settings["world_model_targets"] = tuple(settings["world_model_targets"])
        params = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
        if params and params[0] == "config":
            model = cls(HaloVLMConfig(**settings), **extra)  # config-driven composite model
        else:
            model = cls(**settings, **extra)  # keyword-argument model constructor
        if attach_hooks:
            ModelContractAttacher.attach(model, node_path=model_name)
        return model

    def load_and_validate(self, yaml_path: str | Path) -> dict[str, Any]:
        """Load and statically validate a Section 9.3 or registered model YAML file."""
        self._ensure_registries_loaded()
        raw = StrictYamlLoader.load_file(yaml_path)
        self._reject_placeholders(raw)
        if self._is_registered_model_doc(raw):
            model_name = next(iter(raw["models"]))
            model_spec = dict(raw["models"][model_name])
            self._validate_registered_model(model_name, model_spec)
            block_defs: dict[str, Any] = dict(raw.get("blocks", {}) or {})
            defaults = copy.deepcopy(raw.get("defaults", {}) or {})
            derived: dict[str, str] = {}
        elif SequentialModelExpander.is_sequential_model(raw):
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
    ) -> nn.Module:
        """Instantiate a validated ``GraphModule`` or registered Section 9 model."""
        self._ensure_registries_loaded()
        if isinstance(yaml_path_or_spec, (str, Path)):
            resolved = self.load_and_validate(yaml_path_or_spec)
        elif "model_spec" in yaml_path_or_spec and "model_name" in yaml_path_or_spec:
            resolved = dict(yaml_path_or_spec)
        elif self._is_registered_model_doc(yaml_path_or_spec):
            m_name = next(iter(yaml_path_or_spec["models"]))
            m_spec = dict(yaml_path_or_spec["models"][m_name])
            resolved = {"model_name": m_name, "model_spec": m_spec, "block_defs": {}}
        elif SequentialModelExpander.is_sequential_model(yaml_path_or_spec):
            expander = SequentialModelExpander()
            m_name, m_spec, b_defs = expander.expand(dict(yaml_path_or_spec))
            resolved = {"model_name": m_name, "model_spec": m_spec, "block_defs": b_defs}
        else:
            resolved = {"model_name": "model", "model_spec": dict(yaml_path_or_spec), "block_defs": {}}
        m_spec = resolved["model_spec"]
        if "type" in m_spec and "nodes" not in m_spec:
            return self._build_registered_model(resolved["model_name"], m_spec, attach_hooks)
        return GraphModule(
            m_spec,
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
