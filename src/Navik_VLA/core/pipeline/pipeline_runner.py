"""Topological multi-stage pipeline runner for Section 9.4 recipes."""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from Navik_VLA.core.errors.cycle_error import CycleError
from Navik_VLA.core.errors.unknown_reference_error import UnknownReferenceError
from Navik_VLA.core.nodes.node_graph_builder import NodeGraphBuilder
from Navik_VLA.core.pipeline.gpu_stage_executor import GpuStageExecutor
from Navik_VLA.core.pipeline.recipe_loader import RecipeLoader
from Navik_VLA.core.pipeline.stage_io_validator import StageIOValidator
from Navik_VLA.core.registry import LOSSES, METRICS
from Navik_VLA.hub.navik_background_sync import NavikBackgroundSync
from Navik_VLA.hub.navik_sync_config import NavikSyncConfig


class PipelineRunner:
    """Executes enabled recipe stages in topological ``after:`` order."""

    def __init__(
        self,
        resolved_recipe: Mapping[str, Any],
        output_root: str | Path | None = None,
    ) -> None:
        """Store validated ``resolved_recipe`` and root directory for stage outputs."""
        self.resolved_recipe = dict(resolved_recipe)  # shallow copy root
        if output_root is None:
            configured_root = resolved_recipe.get("output_root") or "outputs/recipes"
            self.output_root = Path(configured_root)  # recipe or default output directory
        else:
            self.output_root = Path(output_root)  # explicit caller override
        self.recipe_name = str(
            resolved_recipe.get("recipe_name") or resolved_recipe.get("name") or "recipe"
        )  # run namespace
        self.seed = int(resolved_recipe.get("seed", 42))  # deterministic seed
        self._resolved = dict(resolved_recipe.get("_resolved", {}))  # pre-resolved sub-configs
        raw_pipe = self._resolved.get("pipeline_spec")
        if not isinstance(raw_pipe, Mapping):
            raw_pipe = (
                resolved_recipe.get("pipeline")
                if isinstance(resolved_recipe.get("pipeline"), Mapping)
                else resolved_recipe.get("stages")
            )
        self.pipeline_entries: dict[str, Any] = dict(
            raw_pipe.get("pipeline", raw_pipe) if isinstance(raw_pipe, Mapping) else {}
        )
        self.io_validator = StageIOValidator()  # input/output checker
        self.builder = NodeGraphBuilder()  # model builder

    def stage_order(self) -> list[str]:
        """Return enabled stages in topological ``after:`` order, skipping disabled stages."""
        order: list[str] = []  # topological order of all stages
        visiting: set[str] = set()  # active DFS stack
        visited: set[str] = set()  # finished stages

        def _visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise CycleError(f"Pipeline cycle detected involving stage '{name}'.")
            visiting.add(name)  # push active
            cfg = self.pipeline_entries[name] or {}
            for dep in cfg.get("after", []) or []:
                if dep not in self.pipeline_entries:
                    raise UnknownReferenceError(
                        f"Pipeline stage '{name}' references unknown 'after' stage '{dep}'."
                    )
                _visit(str(dep))  # visit prerequisite
            visiting.remove(name)  # pop active
            visited.add(name)  # mark complete
            order.append(name)  # append in dependency order

        for stage_name in self.pipeline_entries:
            _visit(str(stage_name))
        return [
            name
            for name in order
            if bool((self.pipeline_entries[name] or {}).get("enabled", True))
        ]

    def stage_dir(self, stage_name: str) -> Path:
        """Return ``<output_root>/<recipe_name>/<stage_name>/``."""
        return self.output_root / self.recipe_name / stage_name

    def load_init_weights(
        self,
        model: nn.Module,
        init_from: str | None,
    ) -> tuple[list[str], list[str]]:
        """Load weights-only checkpoint into ``model`` and return ``(missing_keys, unexpected_keys)``."""
        if init_from is None:
            return ([], [])  # fresh initialization
        stages_map = self._resolved.get("stages", {}) or self.resolved_recipe.get("stages", {})
        if init_from in self.pipeline_entries or init_from in stages_map:
            ckpt_path = self.stage_dir(init_from) / "checkpoint.pt"  # stage artifact
        else:
            ckpt_path = Path(init_from)  # explicit filesystem path
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Init checkpoint not found for '{init_from}': {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # load on CPU
        state_dict = (
            ckpt["model_state_dict"]
            if isinstance(ckpt, Mapping) and "model_state_dict" in ckpt
            else ckpt
        )
        incompatible = model.load_state_dict(state_dict, strict=False)  # weights-only transfer
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if missing or unexpected:
            logger.warning(
                "init_from='{}' unmatched keys: missing={}, unexpected={}",
                init_from,
                missing,
                unexpected,
            )
        else:
            logger.info("init_from='{}' loaded all weights cleanly from {}", init_from, ckpt_path)
        return (missing, unexpected)

    def _make_synthetic_batch(
        self, data_spec: Mapping[str, Any], seed: int
    ) -> dict[str, torch.Tensor]:
        """Generate a deterministic CPU synthetic batch from ``data_spec``."""
        if str(data_spec.get("type", "")) == "synthetic_vla":
            return self._make_synthetic_vla_batch(data_spec, seed)  # VLA multimodal batch
        gen = torch.Generator(device="cpu").manual_seed(seed)  # fixed-seed generator
        batch_size = int(data_spec.get("batch_size", 4))  # B
        seq_len = int(data_spec.get("seq_len", 6))  # S
        model_dim = int(data_spec.get("model_dim", 32))  # D
        inputs = torch.randn((batch_size, seq_len, model_dim), generator=gen)  # [B, S, D]
        targets = torch.randn((batch_size, seq_len, model_dim), generator=gen)  # [B, S, D]
        pad_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)  # [B, S]
        return {"inputs": inputs, "targets": targets, "pad_mask": pad_mask}

    @staticmethod
    def _make_synthetic_vla_batch(
        data_spec: Mapping[str, Any], seed: int
    ) -> dict[str, torch.Tensor]:
        """Generate a deterministic CPU synthetic VLA batch with special token slots."""
        gen = torch.Generator(device="cpu").manual_seed(seed)  # fixed-seed generator
        batch_size = int(data_spec.get("batch_size", 2))  # B
        seq_len = int(data_spec.get("seq_len", 12))  # S
        image_size = int(data_spec.get("image_size", 32))  # H = W
        state_dim = int(data_spec.get("state_dim", 4))  # state width
        model_dim = int(data_spec.get("model_dim", 32))  # D
        vocab_size = int(data_spec.get("vocab_size", 128))  # V
        img_id = int(data_spec.get("image_token_id", 10))  # image placeholder
        act_id = int(data_spec.get("action_token_id", 11))  # action query token
        state_id = int(data_spec.get("state_token_id", 12))  # state placeholder
        wv_id = int(data_spec.get("world_video_token_id", 13))  # world-video query
        special_ids = {img_id, act_id, state_id, wv_id}
        text_pool = [i for i in range(vocab_size) if i not in special_ids]  # valid text IDs
        row_tokens = [img_id, img_id, state_id]  # image (x2) + state (x1)
        row_tokens.extend(text_pool[: max(seq_len - 7, 0)])  # deterministic text tokens
        row_tokens.extend([act_id, act_id, wv_id, wv_id])  # action (x2) + world-video (x2)
        row_tokens = row_tokens[:seq_len]  # ensure exact length S
        input_ids = torch.tensor(row_tokens, dtype=torch.int64).unsqueeze(0).repeat(batch_size, 1)  # [B, S]
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.int64)  # [B, S]
        images = torch.randn((batch_size, 3, image_size, image_size), generator=gen)  # [B, 3, H, W]
        states = torch.randn((batch_size, 1, state_dim), generator=gen)  # [B, 1, state_dim]
        labels = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.int64)  # [B, S]
        targets = torch.randn((batch_size, 2, model_dim), generator=gen)  # [B, 2, D]
        return {
            "images": images,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "states": states,
            "labels": labels,
            "targets": targets,
        }

    @staticmethod
    def _forward_model(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Dispatch either VLA or decoder inputs into ``model``."""
        if "images" in batch:
            return model(
                images=batch["images"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                states=batch["states"],
            )
        return model(inputs=batch["inputs"], pad_mask=batch["pad_mask"])

    @staticmethod
    def _align_labels(labels: torch.Tensor, target_len: int) -> torch.Tensor:
        """Deterministically repeat or slice ``labels [B, S]`` to match ``target_len``."""
        seq_len = int(labels.size(1))  # original length S
        if seq_len == target_len:
            return labels  # exact match
        if seq_len > target_len:
            return labels[:, :target_len]  # truncate excess
        repeats = (target_len + seq_len - 1) // seq_len  # ceiling repeat factor
        return labels.repeat(1, repeats)[:, :target_len]  # deterministic tile + slice

    @staticmethod
    def _resolve_loss_ref(
        ref: str,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
        terms: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Resolve a ``model.*``, ``batch.*``, or ``losses.*`` reference to a tensor."""
        if ref.startswith("model."):
            return out[ref.removeprefix("model.")]  # model output tensor
        if ref.startswith("batch."):
            return batch[ref.removeprefix("batch.")]  # batch field tensor
        if ref.startswith("losses."):
            name = ref.removeprefix("losses.").split(".", 1)[0]  # upstream loss name
            return terms[name]
        raise UnknownReferenceError(f"Unsupported loss input reference: '{ref}'.")

    @staticmethod
    def _compute_output_loss(
        losses_cfg: Mapping[str, Any],
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute training loss strictly from registered ``LOSSES`` declared in ``losses_cfg``."""
        if "tokens" in out:
            return PipelineRunner._eval_loss(losses_cfg, out["tokens"], batch["targets"])
        computed: dict[str, torch.Tensor] = {}  # evaluated leaf loss terms
        total_cfg: Mapping[str, Any] | None = None
        for loss_group in losses_cfg.values():
            raw_losses = loss_group.get("losses", loss_group) if isinstance(loss_group, Mapping) else {}
            for name, entry in raw_losses.items():
                if not isinstance(entry, Mapping):
                    continue
                loss_type = str(entry.get("type", ""))  # registered LOSSES name
                if loss_type == "weighted_sum":
                    total_cfg = entry  # defer combination until leaf terms run
                    continue
                loss_fn = LOSSES.get(loss_type)()  # instantiate registered loss
                raw_inputs = entry.get("inputs", {}) or {}
                kwargs = {
                    k: PipelineRunner._resolve_loss_ref(str(v), out, batch, computed)
                    for k, v in raw_inputs.items()
                }
                if "logits" in kwargs and "labels" in kwargs:
                    target_len = int(kwargs["logits"].size(1))  # T_all after vision splice
                    kwargs["labels"] = PipelineRunner._align_labels(kwargs["labels"], target_len)
                computed[str(name)] = loss_fn(**kwargs)  # []
        if total_cfg is not None:
            weights = dict(total_cfg.get("weights", {}) or {})
            term_inputs = {
                str(k): PipelineRunner._resolve_loss_ref(str(v), out, batch, computed)
                for k, v in (total_cfg.get("inputs", {}) or {}).items()
            }
            return LOSSES.get("weighted_sum")(weights=weights)(**term_inputs)  # []
        if computed:
            return sum(computed.values())  # type: ignore[return-value]
        raise UnknownReferenceError("No loss entries configured in losses_cfg.")

    @staticmethod
    def _select_eval_tensors(
        out: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select ``(prediction, target)`` tensors for metrics computation."""
        if "tokens" in out:
            return (out["tokens"], batch["targets"])  # decoder path
        action_hiddens = out.get("action_hiddens")  # optional [B, N_act, D]
        if action_hiddens is not None and "targets" in batch:
            return (action_hiddens, batch["targets"])  # VLA action head path
        logits = out["logits"]  # fallback [B, T_all, V]
        return (logits, torch.zeros_like(logits))

    @staticmethod
    def _build_optimizer(model: nn.Module, train_spec: Mapping[str, Any]) -> torch.optim.Optimizer:
        """Build optimizer specified in ``train_spec``."""
        opt_name = str(train_spec.get("optimizer", "adamw")).lower()  # optimizer type
        lr = float(train_spec.get("lr", 1.0e-3))  # learning rate
        if opt_name == "adamw":
            return torch.optim.AdamW(model.parameters(), lr=lr)
        return torch.optim.SGD(model.parameters(), lr=lr)

    @staticmethod
    def _eval_loss(
        losses_cfg: Mapping[str, Any], prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute total loss using registered ``LOSSES``."""
        for loss_group in losses_cfg.values():
            raw_losses = loss_group.get("losses", loss_group) if isinstance(loss_group, Mapping) else {}
            if "reconstruction" in raw_losses:
                loss_type = str(raw_losses["reconstruction"].get("type", "mse"))
                loss_cls = LOSSES.get(loss_type)  # look up registered loss
                return loss_cls()(prediction, target)
        loss_cls = LOSSES.get("mse")  # default registered loss
        return loss_cls()(prediction, target)

    @staticmethod
    def _eval_metrics(
        metrics_cfg: Mapping[str, Any], prediction: torch.Tensor, target: torch.Tensor
    ) -> dict[str, float]:
        """Compute scalar metrics using registered ``METRICS``."""
        results: dict[str, float] = {}
        for metric_group in metrics_cfg.values():
            raw_metrics = (
                metric_group.get("metrics", {}) if isinstance(metric_group, Mapping) else {}
            )
            for name, m_cfg in raw_metrics.items():
                metric_cls = METRICS.get(str(m_cfg.get("type", name)))  # look up registered metric
                metric = metric_cls()
                if hasattr(metric, "update") and hasattr(metric, "compute"):
                    if hasattr(metric, "reset"):
                        metric.reset()
                    metric.update(prediction, target)
                    computed = metric.compute()
                    if isinstance(computed, Mapping) and computed:
                        results[str(name)] = float(next(iter(computed.values())))
                    else:
                        results[str(name)] = float(computed.detach().item() if torch.is_tensor(computed) else computed)
                else:
                    val = metric(prediction, target)
                    results[str(name)] = float(val.detach().item() if torch.is_tensor(val) else val)
        return results

    def _run_preprocess(self, sdir: Path) -> dict[str, Any]:
        """Execute lightweight CPU preprocess stage writing ``manifest.json``."""
        manifest_path = sdir / "manifest.json"  # declared output
        payload = {"recipe_name": self.recipe_name, "seed": self.seed, "status": "ok"}
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")  # save manifest
        self.io_validator.check_outputs("preprocess", sdir, {"manifest": manifest_path})
        logger.info("Preprocess complete: {}", manifest_path)
        return {"manifest": str(manifest_path)}

    def _save_checkpoint(
        self, path: Path, model: nn.Module, opt: torch.optim.Optimizer, step: int, stage: str
    ) -> None:
        """Persist model weights, optimizer state, step counter, and RNG state."""
        ckpt = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "step": step,
            "rng_state": torch.get_rng_state(),
            "stage": stage,
            "recipe_name": self.recipe_name,
        }
        torch.save(ckpt, path)  # write checkpoint

    def _run_train_stage(self, stage: str, sdir: Path, resume: str | Path | None) -> dict[str, Any]:
        """Execute a training stage (``pretrain`` / ``midtrain`` / ``posttrain``)."""
        spec = self._resolved.get("stages", {}).get(stage, {})
        train_spec = spec.get("training_spec", {})
        if str(train_spec.get("backend", "")) in GpuStageExecutor.SUPPORTED_BACKENDS:
            init_ref = spec.get("init_from")
            init_ckpt: Path | None = None
            if init_ref is not None:
                stages_map = self._resolved.get("stages", {}) or self.resolved_recipe.get("stages", {})
                init_ckpt = (
                    self.stage_dir(str(init_ref)) / "checkpoint.pt"
                    if (init_ref in self.pipeline_entries or init_ref in stages_map)
                    else Path(str(init_ref))
                )
            return GpuStageExecutor().run(
                stage=stage,
                stage_spec=spec,
                sdir=sdir,
                recipe_name=self.recipe_name,
                stage_dir_fn=self.stage_dir,
                init_ckpt=init_ckpt,
                resume=resume,
                resolved_recipe=self.resolved_recipe,
            )
        if resume is None:
            torch.manual_seed(self.seed)  # deterministic model initialization per recipe seed
        model = self.builder.build_model(spec["model_spec"])  # construct GraphModule
        opt = self._build_optimizer(model, train_spec)  # construct optimizer
        start_step = 0
        if resume is not None:
            ckpt = torch.load(Path(resume), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)  # restore weights
            opt.load_state_dict(ckpt["optimizer_state_dict"])  # restore optimizer
            start_step = int(ckpt.get("step", 0))  # restore step
            if "rng_state" in ckpt:
                torch.set_rng_state(ckpt["rng_state"])  # restore RNG state
        else:
            self.load_init_weights(model, spec.get("init_from"))  # optional transfer
        batch = self._make_synthetic_batch(spec.get("data_spec", {}), self.seed)  # CPU batch
        total_steps = int(train_spec.get("steps", 3))  # configured step count
        last_loss = 0.0
        model.train()
        for step in range(start_step, start_step + total_steps):
            opt.zero_grad()  # clear gradients
            out = self._forward_model(model, batch)  # forward
            loss = self._compute_output_loss(spec.get("losses_spec", {}), out, batch)
            loss.backward()  # backprop
            opt.step()  # optimizer step
            last_loss = float(loss.detach().item())
            logger.info("stage={} step={} loss={:.6f}", stage, step + 1, last_loss)
        ckpt_path = sdir / "checkpoint.pt"
        resolved_path = sdir / "resolved_recipe.yaml"
        self._save_checkpoint(ckpt_path, model, opt, start_step + total_steps, stage)
        RecipeLoader().save_resolved(self.resolved_recipe, resolved_path)  # snapshot recipe
        self.io_validator.check_outputs(
            stage, sdir, {"checkpoint": ckpt_path, "resolved_recipe": resolved_path}
        )
        return {"checkpoint": str(ckpt_path), "steps": start_step + total_steps, "loss": last_loss}

    def _resolve_eval_checkpoint(self, ckpt_ref: str) -> tuple[Path, dict[str, Any]]:
        """Resolve ``evaluation.checkpoint`` as either a stage name or an explicit file path."""
        stages_map = self._resolved.get("stages", {})
        if ckpt_ref in stages_map or ckpt_ref in self.pipeline_entries:
            return self.stage_dir(ckpt_ref) / "checkpoint.pt", stages_map.get(ckpt_ref, {})
        fallback_stage = next(iter(stages_map.values()), {})
        return Path(ckpt_ref), fallback_stage

    def _run_evaluate(self, sdir: Path) -> dict[str, Any]:
        """Load trained checkpoint, compute registered metrics, and write ``metrics.json``."""
        eval_cfg = self._resolved.get("evaluation", {})
        ckpt_ref = str(eval_cfg.get("checkpoint", "pretrain"))
        ckpt_path, stage_spec = self._resolve_eval_checkpoint(ckpt_ref)
        self.io_validator.check_inputs("evaluate", sdir, {"checkpoint": ckpt_path})
        backend = str((stage_spec.get("training_spec") or {}).get("backend", ""))
        if backend in GpuStageExecutor.SUPPORTED_BACKENDS:
            metrics_path = sdir / "metrics.json"
            payload = {"backend": backend, "checkpoint": str(ckpt_path), "delegated": True}
            metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.io_validator.check_outputs("evaluate", sdir, {"metrics": metrics_path})
            logger.info("Evaluate delegated to GPU backend '{}' outputs for {}", backend, ckpt_path)
            return {"delegated": True, "backend": backend, "metrics_path": str(metrics_path)}
        model = self.builder.build_model(stage_spec["model_spec"])
        self.load_init_weights(model, str(ckpt_path))  # load weights
        batch = self._make_synthetic_batch(eval_cfg.get("data_spec", {}), self.seed)
        model.eval()
        with torch.no_grad():
            out = self._forward_model(model, batch)  # forward
            pred, target = self._select_eval_tensors(out, batch)
            scores = self._eval_metrics(eval_cfg.get("metrics_spec", {}), pred, target)
        metrics_path = sdir / "metrics.json"
        metrics_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")  # save metrics
        self.io_validator.check_outputs("evaluate", sdir, {"metrics": metrics_path})
        logger.info("Evaluate complete: {}", scores)
        return {"metrics": scores, "metrics_path": str(metrics_path)}

    def _run_visualize(self, sdir: Path) -> dict[str, Any]:
        """Load checkpoint and save a token-norm visualization PNG using Agg backend."""
        import matplotlib

        matplotlib.use("Agg")  # headless backend
        import matplotlib.pyplot as plt

        eval_cfg = self._resolved.get("evaluation", {})
        ckpt_ref = str(eval_cfg.get("checkpoint", "pretrain"))
        ckpt_path, stage_spec = self._resolve_eval_checkpoint(ckpt_ref)
        self.io_validator.check_inputs("visualize", sdir, {"checkpoint": ckpt_path})
        backend = str((stage_spec.get("training_spec") or {}).get("backend", ""))
        if backend in GpuStageExecutor.SUPPORTED_BACKENDS:
            manifest_path = sdir / "viz_manifest.json"
            payload = {"backend": backend, "checkpoint": str(ckpt_path), "delegated": True}
            manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            logger.info("Visualize delegated to GPU backend '{}' outputs for {}", backend, ckpt_path)
            return {"delegated": True, "backend": backend, "viz_manifest": str(manifest_path)}
        model = self.builder.build_model(stage_spec["model_spec"])
        self.load_init_weights(model, str(ckpt_path))
        batch = self._make_synthetic_batch(eval_cfg.get("data_spec", {}), self.seed)
        model.eval()
        with torch.no_grad():
            out = self._forward_model(model, batch)  # forward
            if "tokens" in out:
                tokens = out["tokens"]  # [B, S, D]
            elif out.get("action_hiddens") is not None:
                tokens = out["action_hiddens"]  # [B, N_act, D]
            else:
                tokens = out["logits"]  # [B, T_all, V]
        norms = tokens.norm(dim=-1).mean(dim=0).cpu().numpy()  # [S]
        viz_path = sdir / "viz.png"
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(norms, marker="o")
        ax.set_title(f"{self.recipe_name} token norms")
        ax.set_xlabel("position")
        ax.set_ylabel("L2 norm")
        fig.tight_layout()
        fig.savefig(viz_path)
        plt.close(fig)
        self.io_validator.check_outputs("visualize", sdir, {"viz": viz_path})
        logger.info("Visualize complete: {}", viz_path)
        return {"viz": str(viz_path)}

    def _build_navik_sync_config(self) -> NavikSyncConfig:
        """Resolve background HF Hub sync config, defaulting disabled when absent."""
        raw_sync = self.resolved_recipe.get("hf_sync")  # optional recipe block
        if isinstance(raw_sync, Mapping):
            sync_cfg = NavikSyncConfig.from_mapping(raw_sync)  # validate explicit config
        else:
            env_enabled = os.environ.get("NAVIK_HF_SYNC") == "1"  # explicit opt-in via env
            sync_cfg = NavikSyncConfig(enabled=env_enabled)  # disabled by default offline
        if sync_cfg.enabled and not sync_cfg.path_in_repo_prefix:
            prefix = f"runs/{self.recipe_name}"  # isolate artifacts by recipe name
            sync_cfg = dataclasses.replace(sync_cfg, path_in_repo_prefix=prefix)
        return sync_cfg  # resolved immutable config

    def run(
        self,
        resume: str | Path | None = None,
        stages_filter: list[str] | None = None,
    ) -> dict[str, Any]:
        """Execute stages in order, optionally resuming or filtering to specific stages."""
        summary: dict[str, Any] = {}  # per-stage results
        allowed = set(stages_filter) if stages_filter else None
        sync_cfg = self._build_navik_sync_config()  # resolve NAVIK HF sync settings
        watch_dirs = [self.output_root / self.recipe_name]  # recipe output directory
        with NavikBackgroundSync(sync_cfg, watch_dirs=watch_dirs):
            for stage in self.stage_order():
                if allowed is not None and stage not in allowed:
                    continue
                sdir = self.stage_dir(stage)
                sdir.mkdir(parents=True, exist_ok=True)  # ensure stage dir exists
                RecipeLoader().save_resolved(self.resolved_recipe, sdir / "resolved_recipe.yaml")
                sink_id = logger.add(str(sdir / "train.log"), level="INFO")  # stage log file
                try:
                    if stage == "preprocess":
                        summary[stage] = self._run_preprocess(sdir)
                    elif stage in ("pretrain", "midtrain", "posttrain"):
                        summary[stage] = self._run_train_stage(stage, sdir, resume)
                    elif stage == "evaluate":
                        summary[stage] = self._run_evaluate(sdir)
                    elif stage == "visualize":
                        summary[stage] = self._run_visualize(sdir)
                    else:
                        logger.info("Skipping unsupported stage '{}'", stage)
                        summary[stage] = {"skipped": True}
                finally:
                    logger.remove(sink_id)  # always detach sink
        return summary
