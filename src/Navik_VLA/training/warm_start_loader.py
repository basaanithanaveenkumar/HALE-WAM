"""Shape-safe cross-stage checkpoint loader with partial DiT target-channel transfer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Navik_VLA.training.checkpoint_loader import CheckpointLoader
from Navik_VLA.training.lora_checkpoint import LoRACheckpoint
from Navik_VLA.training.warm_start_report import WarmStartReport


class WarmStartLoader:
    """Warm-start a model from an earlier stage checkpoint.

    Handles ``model_state_dict`` / ``model`` / raw state dicts cleanly, copies shared
    modalities (e.g. RGB ``[0:3]`` into ``[rgb, depth]`` or ``[rgb, depth, flow]``)
    at DiT channel boundaries, and skips remaining shape-mismatched tensors instead
    of crashing. Raises :class:`ModelStateError` if the checkpoint has an empty
    state dict or matches too few target model weights.
    """

    MIN_LOADED_FRACTION: float = 0.1  # minimum fraction of target base keys that must match

    @staticmethod
    def _extract_state(payload: Any) -> dict[str, torch.Tensor]:
        if isinstance(payload, dict):
            if "model_state_dict" in payload:
                state = payload["model_state_dict"]
                return state if isinstance(state, dict) else {}
            if "model" in payload:
                state = payload["model"]
                return state if isinstance(state, dict) else {}
        return payload

    @staticmethod
    def _resolve_targets(cfg: Any) -> WorldModelTargets | None:
        raw = getattr(cfg, "world_model_targets", None) if cfg is not None else None
        if not raw:
            return None
        try:
            return WorldModelTargets(raw)
        except Exception:
            return None

    @staticmethod
    def _transfer_dit_channels(
        key: str,
        src: torch.Tensor,
        dst: torch.Tensor,
        src_targets: WorldModelTargets | None,
        dst_targets: WorldModelTargets | None,
    ) -> torch.Tensor | None:
        if src_targets is None or dst_targets is None:
            return None
        shared = [name for name in src_targets.spatial_names if name in dst_targets.spatial_names]
        if not shared:
            return None

        c_src, c_dst = src_targets.channels, dst_targets.channels
        out = dst.clone()
        if key.endswith("dit_rgb.patch_embed.weight"):
            if src.ndim != 4 or dst.ndim != 4 or src.shape[0] != dst.shape[0] or src.shape[2:] != dst.shape[2:]:
                return None
            if src.shape[1] != c_src or dst.shape[1] != c_dst:
                return None
            for name in shared:
                out[:, dst_targets.slice(name), :, :] = src[:, src_targets.slice(name), :, :]
            return out

        if key.endswith("dit_rgb.unpatch_embed.weight"):
            if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != dst.shape[1]:
                return None
            if src.shape[0] % c_src != 0 or dst.shape[0] % c_dst != 0:
                return None
            pp_src, pp_dst = src.shape[0] // c_src, dst.shape[0] // c_dst
            if pp_src != pp_dst:
                return None
            src_v = src.view(pp_src, c_src, src.shape[1])
            out_v = out.view(pp_dst, c_dst, dst.shape[1])
            for name in shared:
                out_v[:, dst_targets.slice(name), :] = src_v[:, src_targets.slice(name), :]
            return out_v.reshape_as(out)

        if key.endswith("dit_rgb.unpatch_embed.bias"):
            if src.ndim != 1 or dst.ndim != 1 or src.shape[0] % c_src != 0 or dst.shape[0] % c_dst != 0:
                return None
            pp_src, pp_dst = src.shape[0] // c_src, dst.shape[0] // c_dst
            if pp_src != pp_dst:
                return None
            src_v = src.view(pp_src, c_src)
            out_v = out.view(pp_dst, c_dst)
            for name in shared:
                out_v[:, dst_targets.slice(name)] = src_v[:, src_targets.slice(name)]
            return out_v.reshape_as(out)

        return None

    @classmethod
    def load(
        cls,
        model: nn.Module,
        path: str | Path,
        *,
        config: Any | None = None,
        min_loaded_fraction: float = MIN_LOADED_FRACTION,
    ) -> WarmStartReport:
        """Load matching weights (and partial DiT RGB/modality channels) from ``path`` into ``model``."""
        payload = CheckpointLoader.load(path, map_location="cpu")  # load checkpoint payload on CPU
        raw_state = cls._extract_state(payload)  # unwrap model_state_dict / model mapping
        if not isinstance(raw_state, dict) or not raw_state:  # reject empty or malformed checkpoints
            logger.error(
                "Refusing to warm-start from {}: checkpoint state_dict is empty",
                path,
            )
            raise ModelStateError(
                f"Cannot warm-start from {path}: checkpoint model_state_dict is empty"
            )
        saved_config = payload.get("config") if isinstance(payload, dict) else None
        saved_targets = cls._resolve_targets(saved_config)
        target_targets = cls._resolve_targets(config or getattr(model, "config", None))

        peft_handle = LoRACheckpoint.unload_peft(model)
        try:
            model_state = model.state_dict()
            filtered: dict[str, torch.Tensor] = {}
            loaded = 0
            partial = 0
            mismatched = 0
            unexpected_keys: list[str] = []

            for key, tensor in raw_state.items():
                if LoRACheckpoint.is_lora_key(key):
                    continue
                dst_key = LoRACheckpoint.normalize_key(key)
                if dst_key not in model_state and "." in dst_key:
                    head, tail = dst_key.rsplit(".", 1)
                    candidate = f"{head}.base.{tail}"
                    if candidate in model_state:
                        dst_key = candidate
                if dst_key not in model_state:
                    unexpected_keys.append(key)
                    continue
                dst_tensor = model_state[dst_key]
                # Even when total channel counts tie (e.g. 3-ch RGB vs 3-ch depth+optical_flow),
                # remap per-modality DiT boundaries whenever targets changed across stages.
                is_dit_boundary = dst_key.endswith((
                    "dit_rgb.patch_embed.weight",
                    "dit_rgb.unpatch_embed.weight",
                    "dit_rgb.unpatch_embed.bias",
                ))
                if (
                    is_dit_boundary
                    and saved_targets is not None
                    and target_targets is not None
                    and saved_targets.names != target_targets.names
                ):
                    patched = cls._transfer_dit_channels(dst_key, tensor, dst_tensor, saved_targets, target_targets)
                    if patched is not None:
                        filtered[dst_key] = patched
                        partial += 1
                    else:
                        mismatched += 1
                    continue
                if tensor.shape == dst_tensor.shape:
                    filtered[dst_key] = tensor
                    loaded += 1
                    continue
                patched = cls._transfer_dit_channels(dst_key, tensor, dst_tensor, saved_targets, target_targets)
                if patched is not None:
                    filtered[dst_key] = patched
                    partial += 1
                else:
                    mismatched += 1

            total_loaded = loaded + partial  # count exact and partial DiT matches
            total_target = len(model_state)  # total unwrapped base tensors in target model
            loaded_fraction = total_loaded / total_target if total_target > 0 else 0.0  # coverage ratio
            if total_loaded == 0 or (total_target > 0 and loaded_fraction < min_loaded_fraction):
                logger.error(
                    "Warm-start from {} matched too few weights: loaded={} partial_dit={} "
                    "of {} target keys ({:.1%}, min required {:.1%}); skipped_mismatched={} unexpected={}",
                    path,
                    loaded,
                    partial,
                    total_target,
                    loaded_fraction,
                    min_loaded_fraction,
                    mismatched,
                    len(unexpected_keys),
                )
                raise ModelStateError(
                    f"Warm-start from {path} loaded only {total_loaded}/{total_target} keys "
                    f"({loaded_fraction:.1%}, minimum {min_loaded_fraction:.1%}); "
                    f"refusing to silently train from fresh weights"
                )

            missing, _ = model.load_state_dict(filtered, strict=False)
            LoRACheckpoint.merge_previous_lora(model, path, raw_state, saved_config)
        finally:
            if peft_handle is not None:
                LoRACheckpoint.rewrap_peft(model, peft_handle, config or getattr(model, "config", None))

        report = WarmStartReport(
            loaded=loaded,
            transferred_partial=partial,
            skipped_mismatched=mismatched,
            missing=len(missing),
            unexpected=len(unexpected_keys),
        )
        logger.info(
            "Warm-started from {} (loaded={}, partial_dit={}, skipped_mismatched={}, missing={}, unexpected={})",
            path,
            report.loaded,
            report.transferred_partial,
            report.skipped_mismatched,
            report.missing,
            report.unexpected,
        )
        return report

    @classmethod
    def warm_start_optional(
        cls,
        model: nn.Module,
        path: str | Path | None,
        *,
        config: Any | None = None,
        min_loaded_fraction: float = MIN_LOADED_FRACTION,
    ) -> WarmStartReport | None:
        """Load ``path`` when configured and present on disk; log and skip cleanly if not yet written."""
        if not path:
            return None
        ckpt = Path(path)
        if not ckpt.is_file():
            logger.warning("init_from checkpoint not found at {}; starting with fresh weights", ckpt)
            return None
        return cls.load(model, ckpt, config=config, min_loaded_fraction=min_loaded_fraction)
