"""Dispatches Section 9 GPU recipe stages to ``lean_trainer`` or ``vlm_ppo``."""

from __future__ import annotations

import copy
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from Navik_VLA.core.pipeline.resolved_config_builder import ResolvedConfigBuilder


class GpuStageExecutor:
    """Runs Section 9 GPU training and RL stages while preserving ``checkpoint.pt`` links."""

    SUPPORTED_BACKENDS: frozenset[str] = frozenset({"lean_trainer", "vlm_ppo"})

    @staticmethod
    def _deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
        """Recursively merge ``extra`` onto a copy of ``base``."""
        merged = copy.deepcopy(base)  # avoid mutating caller specs
        for key, value in extra.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
                merged[key] = GpuStageExecutor._deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged

    @staticmethod
    def _publish_checkpoint(src: Path, dst: Path) -> Path:
        """Expose ``src`` at ``dst`` (symlink when supported, else copy)."""
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        try:
            dst.symlink_to(src.resolve())  # zero-copy pointer for downstream stages
        except OSError:
            shutil.copy2(src, dst)  # fallback for restricted filesystems
        return dst

    def run(
        self,
        *,
        stage: str,
        stage_spec: Mapping[str, Any],
        sdir: Path,
        recipe_name: str,
        stage_dir_fn: Callable[[str], Path],
        init_ckpt: Path | None,
        resume: str | Path | None = None,
        resolved_recipe: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a single GPU stage declared with ``backend: lean_trainer | vlm_ppo``."""
        train_spec = dict(stage_spec.get("training_spec") or {})
        backend = str(train_spec.get("backend", "")).strip()
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported GPU backend {backend!r} for stage '{stage}'; "
                f"choose from {sorted(self.SUPPORTED_BACKENDS)}"
            )
        sdir.mkdir(parents=True, exist_ok=True)
        if backend == "lean_trainer":
            return self._run_lean_trainer(
                stage=stage,
                stage_spec=stage_spec,
                train_spec=train_spec,
                sdir=sdir,
                recipe_name=recipe_name,
                init_ckpt=init_ckpt,
                resume=resume,
                resolved_recipe=resolved_recipe,
            )
        return self._run_vlm_ppo(
            stage=stage,
            stage_spec=stage_spec,
            train_spec=train_spec,
            sdir=sdir,
            recipe_name=recipe_name,
            stage_dir_fn=stage_dir_fn,
            init_ckpt=init_ckpt,
            resolved_recipe=resolved_recipe,
        )

    def _run_lean_trainer(
        self,
        *,
        stage: str,
        stage_spec: Mapping[str, Any],
        train_spec: Mapping[str, Any],
        sdir: Path,
        recipe_name: str,
        init_ckpt: Path | None,
        resume: str | Path | None,
        resolved_recipe: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Materialize ``vla_run.yaml`` + ``resolved_config.yaml`` and invoke ``train_lean``."""
        from Navik_VLA.training.lean_trainer import train_lean
        from Navik_VLA.training.train_arg_parser import parse_args

        payload = ResolvedConfigBuilder.compose_vla_payload(
            stage_spec, resolved_recipe, recipe_name=recipe_name, stage=stage
        )

        train_block = dict(payload.get("train") or {})
        ckpt_block = dict(train_block.get("checkpoint") or {})
        ckpt_block["dir"] = str(sdir)
        train_block["checkpoint"] = ckpt_block
        if init_ckpt is not None:
            train_block["init_from"] = str(init_ckpt)
        if resume is not None:
            train_block["resume"] = str(resume)
        payload["train"] = train_block

        log_block = dict(payload.get("logging") or {})
        log_block.setdefault("tensorboard_dir", str(sdir / "tb"))
        payload["logging"] = log_block

        vla_yaml = sdir / "vla_run.yaml"
        vla_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        resolved_cfg = ResolvedConfigBuilder.build_universal_config(
            stage=stage,
            stage_spec=stage_spec,
            payload=payload,
            sdir=sdir,
            resolved_recipe=resolved_recipe,
            init_ckpt=init_ckpt,
            resume=resume,
        )
        resolved_yaml = ResolvedConfigBuilder.write_universal_config(
            sdir / "resolved_config.yaml", resolved_cfg
        )
        logger.info("Running lean_trainer stage '{}' with config {} ({})", stage, vla_yaml, resolved_yaml)

        args = parse_args(["--config", str(vla_yaml)])
        train_lean(args)

        best_ckpt = sdir / "navik_vla_best.pt"
        final_ckpt = sdir / "navik_vla_final.pt"
        src_ckpt = best_ckpt if best_ckpt.is_file() else final_ckpt
        if src_ckpt.is_file():
            self._publish_checkpoint(src_ckpt, sdir / "checkpoint.pt")
        return {
            "backend": "lean_trainer",
            "config": str(vla_yaml),
            "resolved_config": str(resolved_yaml),
            "checkpoint": str(sdir / "checkpoint.pt") if src_ckpt.is_file() else None,
        }

    def _run_vlm_ppo(
        self,
        *,
        stage: str,
        stage_spec: Mapping[str, Any],
        train_spec: Mapping[str, Any],
        sdir: Path,
        recipe_name: str,
        stage_dir_fn: Callable[[str], Path],
        init_ckpt: Path | None,
        resolved_recipe: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Materialize ``vlm_ppo_run.yaml`` + ``resolved_config.yaml`` and invoke ``vlm_ppo.run``."""
        from hale_core.config import load_registered_config

        from Navik_VLA.cli.vlm_ppo import run as run_vlm_ppo

        payload = copy.deepcopy(dict(train_spec.get("rl") or {}))
        algo = str(payload.get("algorithm", "ppo")).lower()
        payload.setdefault("variant", f"{recipe_name}_{stage}")
        payload["output_dir"] = str(sdir)
        if init_ckpt is not None:
            payload["init_from"] = str(init_ckpt)

        trunk_block = dict(payload.get("trunk") or {})
        vla_ref = trunk_block.get("vla_config")
        if isinstance(vla_ref, str) and not Path(vla_ref).is_file():
            candidate = stage_dir_fn(vla_ref) / "vla_run.yaml"
            if candidate.is_file():
                trunk_block["vla_config"] = str(candidate)
        payload["trunk"] = trunk_block

        algo_block = dict(payload.get(algo) or {})
        rl_ckpt = sdir / f"{algo}.pt"
        algo_block["checkpoint"] = str(rl_ckpt)
        payload[algo] = algo_block

        rl_yaml = sdir / "vlm_ppo_run.yaml"
        rl_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        resolved_cfg = ResolvedConfigBuilder.build_universal_config(
            stage=stage,
            stage_spec=stage_spec,
            payload=payload,
            sdir=sdir,
            resolved_recipe=resolved_recipe,
            init_ckpt=init_ckpt,
        )
        resolved_yaml = ResolvedConfigBuilder.write_universal_config(
            sdir / "resolved_config.yaml", resolved_cfg
        )
        logger.info("Running vlm_ppo stage '{}' ({}) with config {} ({})", stage, algo.upper(), rl_yaml, resolved_yaml)

        cfg = load_registered_config(rl_yaml, schema="vlm_ppo")
        run_vlm_ppo("all", cfg)

        if rl_ckpt.is_file():
            self._publish_checkpoint(rl_ckpt, sdir / "checkpoint.pt")
        return {
            "backend": "vlm_ppo",
            "algorithm": algo,
            "config": str(rl_yaml),
            "resolved_config": str(resolved_yaml),
            "checkpoint": str(sdir / "checkpoint.pt") if rl_ckpt.is_file() else None,
        }
