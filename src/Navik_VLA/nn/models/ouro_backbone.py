"""Load ``ByteDance/Ouro-*`` Looped Language Models safely under modern ``transformers``."""

from __future__ import annotations

import functools
import inspect
import sys
from typing import Any

import torch
from loguru import logger


def _compute_default_rope_parameters(
    config: Any,
    device: torch.device | None = None,
    seq_len: int | None = None,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, float]:
    """Compat ``default`` RoPE initializer removed from ``ROPE_INIT_FUNCTIONS`` in transformers >= 5."""
    base = float(getattr(config, "rope_theta", 10000.0))
    partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
    head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, 1.0


def _ensure_default_rope_init() -> None:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ROPE_INIT_FUNCTIONS.setdefault("default", _compute_default_rope_parameters)


def _wrap_causal_mask_fn(fn: Any) -> Any:
    """Adapt transformers <5 ``mask_kwargs`` (``input_embeds``, ``cache_position``) to v5."""
    if getattr(fn, "_navik_ouro_wrapped", False):
        return fn
    sig = inspect.signature(fn)
    params = sig.parameters
    if "input_embeds" in params and "cache_position" in params:
        return fn

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if "input_embeds" in kwargs and "inputs_embeds" not in kwargs and "inputs_embeds" in params:
            kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
        if "past_key_values" in kwargs and "cache" not in kwargs and "cache" in params:
            kwargs["cache"] = kwargs.pop("past_key_values")
        filtered = {k: v for k, v in kwargs.items() if k in params}
        return fn(*args, **filtered)

    _wrapped._navik_ouro_wrapped = True
    return _wrapped


def _patch_ouro_module(model: Any) -> None:
    mod = sys.modules.get(type(model).__module__)
    if mod is not None:
        for attr in ("create_causal_mask", "create_sliding_window_causal_mask"):
            fn = getattr(mod, attr, None)
            if fn is not None:
                setattr(mod, attr, _wrap_causal_mask_fn(fn))

    # OuroModel returns (BaseModelOutputWithPast, hidden_states_list, gate_list); transformers v5's
    # @check_model_inputs does not populate outputs.hidden_states on a 3-tuple return, so backfill
    # outputs.hidden_states with the final normalized hidden state when requested.
    core = getattr(model, "model", None)
    if core is not None and not getattr(core, "_navik_hidden_patched", False):
        orig_forward = core.forward

        @functools.wraps(orig_forward)
        def _forward_with_hidden_states(*args: Any, **kwargs: Any) -> Any:
            need_hs = bool(kwargs.get("output_hidden_states", False))
            res = orig_forward(*args, **kwargs)
            if need_hs and isinstance(res, tuple) and len(res) >= 2:
                outputs, hs_list = res[0], res[1]
                if getattr(outputs, "hidden_states", None) is None:
                    if hs_list:
                        outputs.hidden_states = tuple(hs_list)
                    elif getattr(outputs, "last_hidden_state", None) is not None:
                        outputs.hidden_states = (outputs.last_hidden_state,)
            return res

        core.forward = _forward_with_hidden_states
        core._navik_hidden_patched = True


def load_ouro_backbone(cfg: Any):
    """Load an Ouro LoopLM checkpoint while ensuring ``OuroConfig.pad_token_id`` is populated.

    ``ByteDance/Ouro-*`` checkpoints omit ``pad_token_id`` from ``config.json``; ``OuroModel.__init__``
    reads ``config.pad_token_id`` unconditionally, which raises ``AttributeError`` on strict
    ``transformers`` >= 5 config objects unless defaulted from ``eos_token_id`` first.
    """
    from hale_core.nn.llm.factory import resolve_spec
    from hale_core.nn.llm.hf_backbone import DTYPES, HFCausalLMBackbone
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    _ensure_default_rope_init()
    spec = resolve_spec(cfg)
    repo = cfg.model_id or spec.model_id
    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    if getattr(hf_cfg, "pad_token_id", None) is None:
        hf_cfg.pad_token_id = tokenizer.pad_token_id or getattr(hf_cfg, "eos_token_id", None)
    # Disable unused 96-layer UniversalTransformerCache allocation during inputs_embeds training/eval.
    hf_cfg.use_cache = False

    kwargs: dict[str, Any] = {"config": hf_cfg, "trust_remote_code": True}
    if cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPES[cfg.dtype], **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=DTYPES[cfg.dtype], **kwargs)
    _patch_ouro_module(model)

    logger.info(
        "llm backbone {} loaded from {} ({}, total_ut_steps={})",
        spec.name,
        repo,
        cfg.dtype,
        getattr(hf_cfg, "total_ut_steps", 4),
    )
    return HFCausalLMBackbone(spec, model, tokenizer)
