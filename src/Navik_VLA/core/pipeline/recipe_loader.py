"""Strict YAML recipe loader resolving ``base:`` inheritance and dotted overrides."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError
from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.nodes.strict_yaml_loader import StrictYamlLoader


class RecipeLoader:
    """Loads, resolves, validates, and snapshots Section 9.4 YAML recipes."""

    @staticmethod
    def _apply_dotted_override(target: dict[str, Any], dotted_key: str, value: Any) -> None:
        """Apply a dotted key override (e.g. ``'a.b': 1``) onto ``target`` in place."""
        parts = dotted_key.split(".")  # split dotted path
        cursor = target  # start at root mapping
        for key in parts[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}  # create intermediate dict
            cursor = cursor[key]
        cursor[parts[-1]] = copy.deepcopy(value)  # assign copied value

    def _resolve_inheritance(self, path: Path, seen: set[Path]) -> dict[str, Any]:
        """Load ``path`` strictly and recursively resolve ``base:`` + ``overrides:``."""
        resolved_path = path.resolve()  # normalize for cycle check
        if resolved_path in seen:
            raise CycleError(f"Circular recipe 'base' inheritance involving '{resolved_path}'.")
        raw = StrictYamlLoader.load_file(resolved_path)  # reject duplicate keys
        if "base" not in raw:
            return copy.deepcopy(raw)  # base recipe leaf
        base_ref = str(raw["base"])  # relative base filename
        base_path = (resolved_path.parent / base_ref).resolve()  # resolve beside child
        merged = self._resolve_inheritance(base_path, seen | {resolved_path})  # recurse
        overrides = raw.get("overrides", {}) or {}  # optional dotted overrides
        if not isinstance(overrides, Mapping):
            raise ConfigSchemaError(f"Recipe '{resolved_path}': 'overrides' must be a mapping.")
        for dotted_key, val in overrides.items():
            self._apply_dotted_override(merged, str(dotted_key), val)  # apply without mutation
        for key, val in raw.items():
            if key not in ("base", "overrides"):
                merged[key] = copy.deepcopy(val)  # copy remaining top-level keys
        merged.pop("base", None)  # strip inheritance metadata
        merged.pop("overrides", None)  # strip override metadata
        return merged

    @staticmethod
    def _infer_configs_root(recipe_path: Path) -> Path:
        """Infer the ``configs/`` root directory from a recipe file path."""
        resolved = recipe_path.resolve()  # absolute path
        if resolved.parent.name == "recipes":
            return resolved.parent.parent  # parent of configs/recipes/
        return resolved.parent  # fallback to recipe directory

    @staticmethod
    def _resolve_yaml_ref(configs_root: Path, subdir: str, name: str) -> Path:
        """Resolve a config reference by name under ``configs/<subdir>/<name>.yaml``."""
        candidate = Path(name)  # allow direct path or bare name
        if candidate.suffix in (".yaml", ".yml") and candidate.exists():
            return candidate.resolve()
        filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
        target = configs_root / subdir / filename  # standard 12-folder location
        if not target.exists():
            raise FileNotFoundError(f"Missing {subdir} config '{name}': {target}")
        return target.resolve()

    @staticmethod
    def _validate_pipeline_dag(pipeline_spec: Mapping[str, Any]) -> None:
        """Validate that pipeline ``after:`` references exist and contain no cycles."""
        entries = pipeline_spec.get("pipeline", pipeline_spec)  # unwrap optional root key
        if not isinstance(entries, Mapping) or not entries:
            raise ConfigSchemaError("Pipeline config must define a non-empty 'pipeline' mapping.")
        visiting: set[str] = set()  # active DFS stack
        visited: set[str] = set()  # finished nodes

        def _visit(stage: str) -> None:
            if stage in visited:
                return
            if stage in visiting:
                raise CycleError(f"Pipeline cycle detected involving stage '{stage}'.")
            visiting.add(stage)  # mark active
            cfg = entries[stage] or {}
            for dep in cfg.get("after", []) or []:
                if dep not in entries:
                    raise UnknownReferenceError(
                        f"Pipeline stage '{stage}' references unknown 'after' stage '{dep}'."
                    )
                _visit(str(dep))  # recurse dependency
            visiting.remove(stage)  # pop active
            visited.add(stage)  # mark done

        for stage_name in entries:
            _visit(str(stage_name))

    def _load_list_refs(
        self, configs_root: Path, subdir: str, names: Any
    ) -> dict[str, dict[str, Any]]:
        """Load a list of named YAML configs into a ``{name: spec}`` mapping."""
        items = list(names or [])  # tolerate empty or None
        loaded: dict[str, dict[str, Any]] = {}
        for name in items:
            ref_path = self._resolve_yaml_ref(configs_root, subdir, str(name))
            loaded[str(name)] = StrictYamlLoader.load_file(ref_path)  # strict load
        return loaded

    def _load_list_refs_with_paths(
        self, configs_root: Path, subdir: str, names: Any
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Load named YAML configs and return both ``{name: spec}`` and resolved file paths."""
        items = list(names or [])  # tolerate empty or None
        loaded: dict[str, dict[str, Any]] = {}
        paths: list[str] = []
        for name in items:
            ref_path = self._resolve_yaml_ref(configs_root, subdir, str(name))
            loaded[str(name)] = StrictYamlLoader.load_file(ref_path)  # strict load
            paths.append(str(ref_path))
        return loaded, paths

    def _validate_stage(
        self, configs_root: Path, stage_cfg: Mapping[str, Any], builder: NodeGraphBuilder
    ) -> dict[str, Any]:
        """Load and validate all sub-configs referenced by a single training stage."""
        model_path = self._resolve_yaml_ref(configs_root, "models", str(stage_cfg["model"]))
        model_spec = builder.load_and_validate(model_path)  # static graph validation
        raw_model_yaml = StrictYamlLoader.load_file(model_path)
        if isinstance(raw_model_yaml.get("vla_model"), Mapping):
            model_spec = {**model_spec, "vla_model": copy.deepcopy(dict(raw_model_yaml["vla_model"]))}
        data_path = self._resolve_yaml_ref(configs_root, "data", str(stage_cfg["data"]))
        data_spec = StrictYamlLoader.load_file(data_path)
        proc_path = self._resolve_yaml_ref(configs_root, "processing", str(stage_cfg["processing"]))
        proc_spec = StrictYamlLoader.load_file(proc_path)
        train_path = self._resolve_yaml_ref(configs_root, "training", str(stage_cfg["training"]))
        train_spec = StrictYamlLoader.load_file(train_path)
        losses_spec, losses_paths = self._load_list_refs_with_paths(
            configs_root, "losses", stage_cfg.get("losses")
        )
        metrics_spec, metrics_paths = self._load_list_refs_with_paths(
            configs_root, "metrics", stage_cfg.get("metrics")
        )
        return {
            "model_path": str(model_path),
            "model_spec": model_spec,
            "data_path": str(data_path),
            "data_spec": data_spec,
            "processing_path": str(proc_path),
            "processing_spec": proc_spec,
            "losses_paths": losses_paths,
            "losses_spec": losses_spec,
            "metrics_paths": metrics_paths,
            "metrics_spec": metrics_spec,
            "training_path": str(train_path),
            "training_spec": train_spec,
            "init_from": stage_cfg.get("init_from"),
        }

    def _validate_eval(self, configs_root: Path, eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
        """Load and validate evaluation section sub-configs."""
        return {
            "checkpoint": str(eval_cfg.get("checkpoint", "pretrain")),
            "data_spec": StrictYamlLoader.load_file(
                self._resolve_yaml_ref(configs_root, "data", str(eval_cfg["data"]))
            ),
            "processing_spec": StrictYamlLoader.load_file(
                self._resolve_yaml_ref(configs_root, "processing", str(eval_cfg["processing"]))
            ),
            "metrics_spec": self._load_list_refs(configs_root, "metrics", eval_cfg.get("metrics")),
        }

    @classmethod
    def _sanitize_for_yaml(cls, value: Any) -> Any:
        """Convert ``Path`` objects and nested mappings into plain YAML-safe values."""
        if isinstance(value, Path):
            return str(value)  # stringify paths
        if isinstance(value, Mapping):
            return {str(k): cls._sanitize_for_yaml(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._sanitize_for_yaml(v) for v in value]
        if isinstance(value, tuple):
            return [cls._sanitize_for_yaml(v) for v in value]
        return value

    def load(self, recipe_path: str | Path) -> dict[str, Any]:
        """Load via ``StrictYamlLoader``, resolve ``base:`` + overrides, and validate DAG/configs."""
        path = Path(recipe_path).resolve()  # normalize entry path
        resolved = self._resolve_inheritance(path, set())  # resolve base + overrides
        saved_root = (resolved.get("_resolved") or {}).get("configs_root")
        if saved_root and Path(saved_root).is_dir():
            configs_root = Path(saved_root)  # reuse root from saved snapshot
        else:
            configs_root = self._infer_configs_root(path)  # locate configs/ root
        raw_pipeline = resolved.get("pipeline")  # inline mapping or named pipeline ref
        if isinstance(raw_pipeline, Mapping):
            if not raw_pipeline:
                raise ConfigSchemaError(
                    f"Recipe '{path}' must declare a non-empty 'pipeline' mapping."
                )
            nested = raw_pipeline.get("pipeline")
            if isinstance(nested, Mapping):
                pipeline_spec = copy.deepcopy(dict(raw_pipeline))  # already wrapped
            else:
                pipeline_spec = {"pipeline": copy.deepcopy(dict(raw_pipeline))}  # normalize wrapper
            self._validate_pipeline_dag(pipeline_spec)  # validate inline DAG
        elif isinstance(raw_pipeline, str) and raw_pipeline.strip():
            pipeline_spec = StrictYamlLoader.load_file(
                self._resolve_yaml_ref(configs_root, "pipelines", raw_pipeline.strip())
            )
            self._validate_pipeline_dag(pipeline_spec)  # validate named DAG before running
        else:
            raise ConfigSchemaError(f"Recipe '{path}' must declare a 'pipeline' field.")
        logging_name = str(resolved.get("logging", "default"))  # default logging config
        logging_path = self._resolve_yaml_ref(configs_root, "logging", logging_name)
        logging_spec = StrictYamlLoader.load_file(logging_path)
        builder = NodeGraphBuilder()  # shared validator for model specs
        stages = {
            str(name): self._validate_stage(configs_root, cfg, builder)
            for name, cfg in (resolved.get("stages") or {}).items()
        }
        eval_cfg = resolved.get("evaluation")
        resolved_eval = self._validate_eval(configs_root, eval_cfg) if eval_cfg else {}
        resolved_viz, viz_paths = self._load_list_refs_with_paths(
            configs_root, "visualization", resolved.get("visualization")
        )
        resolved["_resolved"] = {
            "configs_root": str(configs_root),
            "pipeline_spec": pipeline_spec,
            "logging_path": str(logging_path),
            "logging_spec": logging_spec,
            "stages": stages,
            "evaluation": resolved_eval,
            "visualization_paths": viz_paths,
            "visualization": resolved_viz,
        }
        return resolved

    def save_resolved(
        self,
        resolved_recipe: Mapping[str, Any],
        target_path: str | Path,
    ) -> Path:
        """Write the fully resolved recipe snapshot to ``target_path`` and return its path."""
        out_path = Path(target_path)  # target file path
        out_path.parent.mkdir(parents=True, exist_ok=True)  # ensure parent dir exists
        cleaned = {
            str(k): self._sanitize_for_yaml(v)
            for k, v in resolved_recipe.items()
            if k not in ("base", "overrides")
        }
        text = yaml.safe_dump(cleaned, sort_keys=False)  # serialize clean YAML
        out_path.write_text(text, encoding="utf-8")  # write snapshot
        return out_path
