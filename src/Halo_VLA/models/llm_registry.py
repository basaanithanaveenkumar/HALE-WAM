"""HALE-WAM LLM backbone registrations (LFM3, MiniCPM5, ByteDance Ouro LoopLM, ByteDance Sa2VA)."""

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

#: LFM2.5 hybrid decoder: attention (q/k/v/o_proj), gated short-conv (in_proj/out_proj), SwiGLU (w1/w2/w3).
LFM2_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
)

#: Standard Llama/Qwen/Ouro linear projections (attention + gated SwiGLU MLP).
LLAMA_MLP_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

#: Backbones whose HF repos rely on ``auto_map`` custom modeling code.
TRUST_REMOTE_CODE_BACKBONES: frozenset[str] = frozenset(
    {
        "lfm3-1.7b",
        "lfm3-1.7b-base",
        "lfm3-omni-2b",
        "ouro-1.4b",
        "ouro-1.4b-thinking",
        "ouro-2.6b",
        "ouro-2.6b-thinking",
        "sa2va-1b",
        "sa2va-4b",
    }
)

_REGISTERED = False


def register_hale_wam_llms() -> None:
    """Register HALE-WAM curated LLM backbones in ``hale_core.nn.llm`` once (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from hale_core.nn.llm.registry import is_registered, register_llm_backbone
    from hale_core.nn.llm.spec import LLMBackboneSpec

    specs = (
        LLMBackboneSpec(
            name="lfm2.5-350m",
            family="lfm2.5",
            source="hf",
            model_id="LiquidAI/LFM2.5-350M",
            params_b=0.35,
            lora_targets=LFM2_TARGETS,
            modality="text",
            attention="conv_hybrid",
            license="LFM Open License (non-commercial)",
            paper="Liquid AI, LFM2.5-350M (2026)",
            notes="Experimental non-commercial 350M conv/attention hybrid from configs/master_exp_lfm25_350m/.",
        ),
        LLMBackboneSpec(
            name="slm4all-v1",
            family="llama",
            source="hf",
            model_id="slm4all/SLM4ALL-v1",
            params_b=0.135,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="full",
            license="Apache-2.0",
            paper="SLM4ALL, SLM4ALL-v1 (fine-tuned from SmolLM2-135M-Instruct)",
            notes="Default HALE-WAM master LLM backbone: 135M Llama-arch edge model.",
        ),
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
        LLMBackboneSpec(
            name="minicpm5-1b",
            family="minicpm5",
            source="hf",
            model_id="openbmb/MiniCPM5-1B",
            params_b=1.08,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="gqa",
            license="Apache-2.0",
            paper="OpenBMB, MiniCPM5-1B",
            notes="Compact 1.08B Llama-arch edge LLM used for configs/nano/.",
        ),
        LLMBackboneSpec(
            name="minicpm5-2b",
            family="minicpm5",
            source="hf",
            model_id="openbmb/MiniCPM5-2B",
            params_b=2.52,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="gqa",
            license="Apache-2.0",
            paper="OpenBMB, MiniCPM5-2B",
            notes="Long-context 2.52B Llama-arch dense LLM (hidden_size=2048).",
        ),
        LLMBackboneSpec(
            name="ouro-1.4b",
            family="ouro",
            source="hf",
            model_id="ByteDance/Ouro-1.4B",
            params_b=1.40,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="mha",
            license="Apache-2.0",
            paper="ByteDance, Ouro: Pre-trained Looped Language Models (arXiv:2510.25741)",
            notes="1.4B recurrent-depth Looped LM (24 layers x 4 UT steps); base pretrain/midtrain.",
        ),
        LLMBackboneSpec(
            name="ouro-1.4b-thinking",
            family="ouro",
            source="hf",
            model_id="ByteDance/Ouro-1.4B-Thinking",
            params_b=1.40,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="mha",
            license="Apache-2.0",
            paper="ByteDance, Ouro: Pre-trained Looped Language Models (arXiv:2510.25741)",
            notes="1.4B reasoning-tuned Looped LM for post-training/SFT.",
        ),
        LLMBackboneSpec(
            name="ouro-2.6b",
            family="ouro",
            source="hf",
            model_id="ByteDance/Ouro-2.6B",
            params_b=2.60,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="mha",
            license="Apache-2.0",
            paper="ByteDance, Ouro: Pre-trained Looped Language Models (arXiv:2510.25741)",
            notes="2.6B recurrent-depth Looped LM.",
        ),
        LLMBackboneSpec(
            name="ouro-2.6b-thinking",
            family="ouro",
            source="hf",
            model_id="ByteDance/Ouro-2.6B-Thinking",
            params_b=2.60,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="text",
            attention="mha",
            license="Apache-2.0",
            paper="ByteDance, Ouro: Pre-trained Looped Language Models (arXiv:2510.25741)",
            notes="2.6B reasoning-tuned Looped LM.",
        ),
        LLMBackboneSpec(
            name="sa2va-1b",
            family="sa2va",
            source="hf",
            model_id="ByteDance/Sa2VA-1B",
            params_b=1.16,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="vision-language",
            attention="gqa",
            license="Apache-2.0",
            paper="ByteDance, Sa2VA: Marrying SAM2 with LLaVA for Dense Grounded Understanding",
            notes="Qwen2 text tower extracted from Sa2VAChatModel (1.16B total checkpoint).",
        ),
        LLMBackboneSpec(
            name="sa2va-4b",
            family="sa2va",
            source="hf",
            model_id="ByteDance/Sa2VA-4B",
            params_b=3.94,
            lora_targets=LLAMA_MLP_TARGETS,
            modality="vision-language",
            attention="gqa",
            license="Apache-2.0",
            paper="ByteDance, Sa2VA: Marrying SAM2 with LLaVA for Dense Grounded Understanding",
            notes="Qwen2 text tower extracted from Sa2VAChatModel (3.94B total checkpoint).",
        ),
    )
    for spec in specs:
        if not is_registered(spec.name):
            register_llm_backbone(spec)
    _REGISTERED = True
