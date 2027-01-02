"""Extract the Qwen2 text tower directly from ``ByteDance/Sa2VA-*`` checkpoints for ``NavikVLM``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from Navik_VLA.core.exceptions import NavikVLAConfigError


def _load_sa2va_language_state_dict(repo: str) -> dict[str, torch.Tensor]:
    """Download only shards containing ``language_model.*`` tensors and strip the prefix."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    prefix = "language_model."
    try:
        idx_path = hf_hub_download(repo, "model.safetensors.index.json")
        weight_map: dict[str, str] = json.loads(Path(idx_path).read_text())["weight_map"]
        shard_names = sorted(
            {fname for k, fname in weight_map.items() if k.startswith(prefix)}
        )
    except EntryNotFoundError:
        shard_names = ["model.safetensors"]

    for shard_name in shard_names:
        shard_path = hf_hub_download(repo, shard_name)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    state[key[len(prefix) :]] = f.get_tensor(key)

    if not state:
        raise NavikVLAConfigError(f"{repo}: found no '{prefix}*' weights in safetensors checkpoint")
    return state


def load_sa2va_text_backbone(cfg: Any):
    """Build the causal LM from ``Sa2VA``'s ``llm_config`` and load only its ``language_model.*`` weights.

    Loading via ``llm_config`` + safetensors avoids ``Sa2VAChatModel``'s remote ``flash_attn`` import
    check on macOS/CPU and drops the unused InternViT and SAM2 grounding weights cleanly.
    """
    from hale_core.nn.llm.factory import resolve_spec
    from hale_core.nn.llm.hf_backbone import DTYPES, HFCausalLMBackbone
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    spec = resolve_spec(cfg)
    repo = cfg.model_id or spec.model_id
    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    raw_cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    llm_dict = raw_cfg.get("llm_config")
    if not isinstance(llm_dict, dict):
        raise NavikVLAConfigError(f"{repo}: config.json missing 'llm_config' section")

    llm_dict = dict(llm_dict)
    model_type = str(llm_dict.pop("model_type"))
    llm_cfg = AutoConfig.for_model(model_type, **llm_dict)
    if cfg.attn_implementation:
        llm_cfg._attn_implementation = cfg.attn_implementation

    target_dtype = DTYPES[cfg.dtype]
    # Instantiate on CPU without triggering Sa2VAChatModel remote code, then cast and load weights.
    lm = AutoModelForCausalLM.from_config(llm_cfg).to(dtype=target_dtype)
    state = _load_sa2va_language_state_dict(repo)
    cast_state = {k: v.to(dtype=target_dtype) for k, v in state.items()}
    missing, unexpected = lm.load_state_dict(cast_state, strict=False)
    real_missing = [k for k in missing if k != "lm_head.weight" or not getattr(llm_cfg, "tie_word_embeddings", False)]
    if real_missing or unexpected:
        raise NavikVLAConfigError(
            f"{repo}: mismatched language_model weights (missing={real_missing}, unexpected={unexpected})"
        )
    if getattr(llm_cfg, "tie_word_embeddings", False):
        lm.tie_weights()

    logger.info("llm backbone {} loaded text tower from {} ({})", spec.name, repo, cfg.dtype)
    return HFCausalLMBackbone(spec, lm, tokenizer)
