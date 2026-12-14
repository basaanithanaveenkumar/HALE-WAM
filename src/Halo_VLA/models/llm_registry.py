"""HALE-WAM LLM backbone registrations (LiquidAI LFM3-1.7B, LFM3-1.7B-Base, LFM3-Omni-2B)."""

from __future__ import annotations

#: LFM3 hybrid decoder: attention (q/k/v/o_proj), short conv (in_proj/out_proj), SwiGLU (w1/w2/w3).
LFM3_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
)

#: Backbones whose HF repos rely on ``auto_map`` custom modeling code.
TRUST_REMOTE_CODE_BACKBONES: frozenset[str] = frozenset(
    {"lfm3-1.7b", "lfm3-1.7b-base", "lfm3-omni-2b"}
)

_REGISTERED = False


def register_hale_wam_llms() -> None:
    """Register LiquidAI LFM3 backbones in ``hale_core.nn.llm`` once (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from hale_core.nn.llm.registry import is_registered, register_llm_backbone
    from hale_core.nn.llm.spec import LLMBackboneSpec

    specs = (
        LLMBackboneSpec(
            name="lfm3-1.7b-base",
            family="lfm3",
            source="hf",
            model_id="LiquidAI/LFM3-1.7B-Base",
            params_b=1.73,
            lora_targets=LFM3_TARGETS,
            modality="text",
            attention="conv_hybrid",
            license="LFM Open License",
            paper="Liquid AI, LFM3-1.7B-Base (2026)",
            notes="Default HALE-WAM base LLM backbone (tri-hybrid short-conv + SWA + global attention).",
        ),
        LLMBackboneSpec(
            name="lfm3-1.7b",
            family="lfm3",
            source="hf",
            model_id="LiquidAI/LFM3-1.7B",
            params_b=1.73,
            lora_targets=LFM3_TARGETS,
            modality="text",
            attention="conv_hybrid",
            license="LFM Open License",
            paper="Liquid AI, LFM3-1.7B (2026)",
            notes="Default HALE-WAM instruct/post-trained LLM backbone with LoRA.",
        ),
        LLMBackboneSpec(
            name="lfm3-omni-2b",
            family="lfm3-omni",
            source="hf",
            model_id="LiquidAI/LFM3-Omni-2B",
            params_b=2.00,
            lora_targets=LFM3_TARGETS,
            modality="vision-language",
            attention="conv_hybrid",
            license="LFM Open License",
            paper="Liquid AI, LFM3-Omni-2B (2026)",
            notes="Any-to-any multimodal omni model; handled by Lfm3OmniDecoder.",
        ),
    )
    for spec in specs:
        if not is_registered(spec.name):
            register_llm_backbone(spec)
    _REGISTERED = True
