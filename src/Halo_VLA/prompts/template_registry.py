"""LLaMA-Factory style prompt template registry and automatic backbone resolution."""

from __future__ import annotations

from hale_core.registry import NamedRegistry

from Halo_VLA.exceptions import HaloVLAConfigError

from .prompt_template import PromptTemplate

PROMPT_TEMPLATES = NamedRegistry("prompt_template")

def _register_template(tpl: PromptTemplate) -> None:
    PROMPT_TEMPLATES.register_module(name=tpl.name, module=lambda t=tpl: t)


_CHATML_KW = dict(
    system_slot="<|im_start|>system\n{{content}}<|im_end|>\n",
    user_slot="<|im_start|>user\n{{content}}<|im_end|>\n",
    assistant_slot="<|im_start|>assistant\n{{content}}<|im_end|>\n",
    assistant_open="<|im_start|>assistant\n",
    stop_words=("<|im_end|>",),
)

for _name in ("chatml", "lfm3", "qwen", "default"):
    _register_template(PromptTemplate(name=_name, **_CHATML_KW))

_register_template(
    PromptTemplate(
        name="llama3",
        bos="<|begin_of_text|>",
        system_slot="<|start_header_id|>system<|end_header_id|>\n\n{{content}}<|eot_id|>",
        user_slot="<|start_header_id|>user<|end_header_id|>\n\n{{content}}<|eot_id|>",
        assistant_slot="<|start_header_id|>assistant<|end_header_id|>\n\n{{content}}<|eot_id|>",
        assistant_open="<|start_header_id|>assistant<|end_header_id|>\n\n",
        stop_words=("<|eot_id|>",),
    )
)

_register_template(
    PromptTemplate(
        name="gemma",
        bos="<bos>",
        system_slot="{{content}}\n\n",
        user_slot="<start_of_turn>user\n{{content}}<end_of_turn>\n",
        assistant_slot="<start_of_turn>model\n{{content}}<end_of_turn>\n",
        assistant_open="<start_of_turn>model\n",
        stop_words=("<end_of_turn>",),
        system_in_first_user=True,
    )
)

_register_template(
    PromptTemplate(
        name="mistral",
        bos="<s>",
        system_slot="<<SYS>>\n{{content}}\n<</SYS>>\n\n",
        user_slot="[INST] {{content}} [/INST]",
        assistant_slot="{{content}}</s>",
        assistant_open="",
        stop_words=("</s>",),
        system_in_first_user=True,
    )
)

_register_template(
    PromptTemplate(
        name="alpaca",
        system_slot="{{content}}\n\n",
        user_slot="### Instruction:\n{{content}}\n\n",
        assistant_slot="### Response:\n{{content}}\n\n",
        assistant_open="### Response:\n",
        stop_words=("###",),
    )
)

_register_template(
    PromptTemplate(
        name="vicuna",
        system_slot="SYSTEM: {{content}}\n",
        user_slot="USER: {{content}}\n",
        assistant_slot="ASSISTANT: {{content}}</s>\n",
        assistant_open="ASSISTANT: ",
        stop_words=("</s>",),
    )
)

_register_template(
    PromptTemplate(
        name="plain",
        system_slot="{{content}}\n",
        user_slot="{{content}}\n",
        assistant_slot="{{content}}\n",
        assistant_open="",
    )
)


def resolve_template_name(template: str | None, llm_backbone: str | None = None) -> str:
    """Resolve ``"auto"`` or ``None`` from ``llm_backbone``, matching LLaMA-Factory presets."""
    if template and template != "auto":
        if template not in PROMPT_TEMPLATES:
            raise HaloVLAConfigError(
                f"unknown prompt template {template!r}; available: {sorted(PROMPT_TEMPLATES.module_dict)}"
            )
        return template

    backbone = (llm_backbone or "").lower()
    if backbone.startswith("lfm3") or backbone == "omni":
        return "lfm3"
    if backbone.startswith(("qwen", "cosmos", "lfm2", "sa2va")):
        return "qwen"
    if backbone.startswith(("minicpm5", "ouro", "slm4all")):
        return "chatml"
    if "llama" in backbone:
        return "llama3"
    if "gemma" in backbone:
        return "gemma"
    if "mistral" in backbone or "ministral" in backbone:
        return "mistral"
    return "chatml"


def get_prompt_template(
    template: str | None = "auto", llm_backbone: str | None = None
) -> PromptTemplate:
    """Return the :class:`PromptTemplate` selected by ``template`` and ``llm_backbone``."""
    resolved = resolve_template_name(template, llm_backbone=llm_backbone)
    return PROMPT_TEMPLATES.get(resolved)()
