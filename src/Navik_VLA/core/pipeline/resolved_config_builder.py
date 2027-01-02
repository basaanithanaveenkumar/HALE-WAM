"""Composes modular subfolder configs into a Helion-style universal ``resolved_config.yaml``."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class ResolvedConfigBuilder:
    """Merges modular Section 9 configs and emits Helion-style ``resolved_config.yaml``."""

    @staticmethod
    def _deep_merge(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
        """Recursively merge ``extra`` onto a deep copy of ``base``."""
        merged = copy.deepcopy(dict(base))  # never mutate caller dicts
        for key, value in extra.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
                merged[key] = ResolvedConfigBuilder._deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged

    @staticmethod
    def _relativize(path_value: Any) -> Any:
        """Convert absolute paths inside the repository root into clean relative strings."""
        if path_value is None:
            return None
        raw = str(path_value)
        if not raw:
            return None
        p = Path(raw)
        cwd = Path.cwd().resolve()
        try:
            return str(p.resolve().relative_to(cwd))
        except ValueError:
            return raw

    @classmethod
    def compose_vla_payload(
        cls,
        stage_spec: Mapping[str, Any],
        resolved_recipe: Mapping[str, Any] | None = None,
        *,
        recipe_name: str = "",
        stage: str = "",
    ) -> dict[str, Any]:
        """Merge model, viz, logging, training, model overrides, and data specs into a VLA payload."""
        resolved_meta = dict((resolved_recipe or {}).get("_resolved") or {})
        model_spec = dict(stage_spec.get("model_spec") or {})
        train_spec = dict(stage_spec.get("training_spec") or {})
        data_spec = dict(stage_spec.get("data_spec") or {})
        viz_specs = dict(resolved_meta.get("visualization") or {})
        log_spec = dict(resolved_meta.get("logging_spec") or {})

        payload: dict[str, Any] = {}
        if isinstance(model_spec.get("vla_model"), Mapping):
            payload["model"] = copy.deepcopy(dict(model_spec["vla_model"]))  # base model block

        for viz_entry in viz_specs.values():
            if isinstance(viz_entry, Mapping) and isinstance(viz_entry.get("vla_viz"), Mapping):
                existing = dict(payload.get("viz") or {})
                payload["viz"] = cls._deep_merge(existing, viz_entry["vla_viz"])

        if isinstance(log_spec.get("vla_logging"), Mapping):
            existing_log = dict(payload.get("logging") or {})
            payload["logging"] = cls._deep_merge(existing_log, log_spec["vla_logging"])

        if isinstance(train_spec.get("vla"), Mapping):
            payload = cls._deep_merge(payload, train_spec["vla"])  # legacy inline vla support

        if isinstance(train_spec.get("model_overrides"), Mapping):
            existing_model = dict(payload.get("model") or {})
            payload["model"] = cls._deep_merge(existing_model, train_spec["model_overrides"])

        if isinstance(train_spec.get("train"), Mapping):
            existing_train = dict(payload.get("train") or {})
            payload["train"] = cls._deep_merge(existing_train, train_spec["train"])

        if "variant" in train_spec and "variant" not in payload:
            payload["variant"] = train_spec["variant"]
        if "device" in train_spec and "device" not in payload:
            payload["device"] = train_spec["device"]

        if isinstance(data_spec.get("vla"), Mapping):
            payload = cls._deep_merge(payload, data_spec["vla"])  # data overrides win

        default_variant = f"{recipe_name}_{stage}" if (recipe_name or stage) else "hale_wam_run"
        payload.setdefault("variant", default_variant)
        return payload

    @classmethod
    def build_universal_config(
        cls,
        *,
        stage: str,
        stage_spec: Mapping[str, Any],
        payload: Mapping[str, Any],
        sdir: Path,
        resolved_recipe: Mapping[str, Any] | None = None,
        init_ckpt: Path | None = None,
        resume: str | Path | None = None,
    ) -> dict[str, Any]:
        """Build a Helion-style flat+structured universal ``resolved_config.yaml`` dictionary."""
        resolved_meta = dict((resolved_recipe or {}).get("_resolved") or {})
        train_spec = dict(stage_spec.get("training_spec") or {})
        train_cfg = dict(payload.get("train") or {})
        data_cfg = dict(payload.get("data") or {})
        hf_stream = dict(data_cfg.get("hf_stream") or {})
        metrics_paths = [cls._relativize(p) for p in (stage_spec.get("metrics_paths") or [])]
        viz_paths = [cls._relativize(p) for p in (resolved_meta.get("visualization_paths") or [])]

        schedule_cfg = copy.deepcopy(dict(train_spec.get("schedule") or {}))
        if not schedule_cfg:
            schedule_cfg = {"type": "cosine", "warmup_fraction": 0.05, "min_lr_ratio": 0.05}

        raw_hf_sync = (resolved_recipe or {}).get("hf_sync")
        hf_sync_cfg = copy.deepcopy(dict(raw_hf_sync)) if isinstance(raw_hf_sync, Mapping) else {"enabled": False}

        sim_task = data_cfg.get("sim_task", payload.get("task", {}).get("kind"))
        robot_name = str(hf_stream.get("robot") or ("bimanual_panda" if sim_task else "unknown"))
        resolved: dict[str, Any] = {
            "precision": train_cfg.get("precision", "bf16"),
            "optimizer": copy.deepcopy(dict(train_cfg.get("optimizer") or {})),
            "schedule": schedule_cfg,
            "num_epochs": train_cfg.get("epochs"),
            "batch_size": train_cfg.get("batch_size"),
            "grad_accum_steps": train_cfg.get("grad_accum_steps"),
            "lr": train_cfg.get("lr"),
            "finetune_lr": train_cfg.get("finetune_lr"),
            "weight_decay": train_cfg.get("weight_decay"),
            "grad_clip_norm": train_cfg.get("grad_clip"),
            "ema_decay": train_cfg.get("ema_decay"),
            "action_loss_weight": train_cfg.get("action_loss_weight"),
            "seed": int((resolved_recipe or {}).get("seed", 42)),
            "output_dir": cls._relativize(sdir),
            "stage": stage,
            "backend": train_spec.get("backend"),
            "model_config": cls._relativize(stage_spec.get("model_path")),
            "data_mix_config": cls._relativize(stage_spec.get("data_path")),
            "training_config": cls._relativize(stage_spec.get("training_path")),
            "metrics_config": metrics_paths[0] if len(metrics_paths) == 1 else metrics_paths,
            "viz_config": viz_paths[0] if len(viz_paths) == 1 else viz_paths,
            "logging_config": cls._relativize(resolved_meta.get("logging_path")),
            "robot": robot_name,
            "sim_task": sim_task,
            "sim_cameras": copy.deepcopy(data_cfg.get("sim_cameras")),
            "model": copy.deepcopy(dict(payload.get("model") or {})),
            "data": copy.deepcopy(data_cfg),
            "viz": copy.deepcopy(dict(payload.get("viz") or {})),
            "eval": copy.deepcopy(dict(payload.get("eval") or {})),
            "hf_sync": hf_sync_cfg,
            "init_from": cls._relativize(init_ckpt) if init_ckpt is not None else payload.get("init_from"),
            "resume_from": str(resume) if resume is not None else train_cfg.get("resume"),
            "auto_resume": True,
        }
        return resolved

    @staticmethod
    def write_universal_config(target_path: str | Path, payload: Mapping[str, Any]) -> Path:
        """Persist ``resolved_config.yaml`` preserving key order and return its path."""
        out_path = Path(target_path)  # destination file
        out_path.parent.mkdir(parents=True, exist_ok=True)  # ensure directory exists
        out_path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")
        return out_path
