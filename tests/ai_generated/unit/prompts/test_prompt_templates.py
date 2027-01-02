"""Unit tests for LLaMA-Factory style prompt templates and conversation masking."""

from __future__ import annotations

import torch

from Navik_VLA.core.config.sections.data.vla_data_config import VLADataConfig
from Navik_VLA.core.prompts import PROMPT_TEMPLATES, get_prompt_template, resolve_template_name


class _CharTokenizer:
    """Minimal byte/char-level tokenizer so prefix span masking can be tested exactly."""

    pad_token_id = 0

    def __call__(self, text: str, max_length: int = 512, truncation: bool = True, **kwargs):
        ids = [ord(ch) + 1 for ch in text][:max_length]
        if kwargs.get("return_tensors") == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_registered_templates_and_auto_resolution() -> None:
    for name in ("chatml", "qwen", "llama3", "gemma", "mistral", "alpaca", "vicuna", "plain"):
        assert name in PROMPT_TEMPLATES

    assert resolve_template_name("auto", "visionpsy2-490m") == "qwen"
    assert resolve_template_name("auto", "qwen3.5-0.8b") == "qwen"
    assert resolve_template_name("auto", "smolvlm2-256m") == "chatml"
    assert resolve_template_name("auto", "slm4all-v1") == "chatml"
    assert resolve_template_name("auto", "gemma4-e2b") == "gemma"
    assert resolve_template_name("auto", "ministral3-8b-instruct") == "mistral"
    assert resolve_template_name("auto", None) == "chatml"


def test_template_formats_turns_and_masks_only_non_assistant_spans() -> None:
    tok = _CharTokenizer()
    for tpl_name in ("chatml", "llama3", "gemma", "mistral", "alpaca"):
        tpl = get_prompt_template(tpl_name)
        rendered, spans = tpl.format_conversation(
            system_prompt="You are a VLA agent.",
            turns=[("user", "<image> Pick up cube"), ("assistant", "<halo_action>")],
        )
        assert "<image> Pick up cube" in rendered
        assert "<halo_action>" in rendered
        assert "".join(text for _, text in spans) == rendered

        input_ids, attention_mask, labels = tpl.encode_supervised(
            tok,
            user_body="<image> Pick up cube",
            assistant_body="<halo_action>",
            system_prompt="You are a VLA agent.",
            max_seq_len=512,
        )
        assert input_ids.ndim == 1
        assert attention_mask.sum().item() == input_ids.numel()
        # Prompt tokens masked to -100; assistant answer tokens remain valid (> 0).
        assert (labels == -100).any()
        assert (labels != -100).any()


def test_generation_prompt_leaves_assistant_turn_open() -> None:
    tpl = get_prompt_template("llama3")
    gen_prompt = tpl.build_generation_prompt(
        system_prompt="Robot assistant.",
        user_body="<image> <state> Grasp bar",
        assistant_prefix_tokens="<halo_action>",
    )
    assert "<|start_header_id|>user<|end_header_id|>" in gen_prompt
    assert gen_prompt.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n<halo_action>")


def test_vla_data_config_exposes_template_arg() -> None:
    cfg = VLADataConfig.model_validate({"dataset": "egocentric", "template": "llama3"})
    assert cfg.train_arguments()["prompt_template"] == "llama3"
