"""HALE-WAM LLM/VLM backbone registrations (Apache-2.0 only; LFM archived on archive/lfm-models)."""

from __future__ import annotations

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
    """Register HALE-WAM curated Apache-2.0 LLM/VLM backbones in ``hale_core.nn.llm`` once (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from hale_core.nn.llm.registry import is_registered, register_llm_backbone
    from hale_core.nn.llm.spec import QWEN3_5_TARGETS, LLMBackboneSpec

    specs = (
        LLMBackboneSpec(
            name="visionpsy2-490m",
            family="qwen3.5",
            source="hf",
            model_id="qvac/VisionPsy2-490M",
            params_b=0.49,
            lora_targets=QWEN3_5_TARGETS,
            modality="vision-language",
            attention="linear_hybrid",
            license="Apache-2.0",
            paper="QVAC, VisionPsy2-490M (pruned from Qwen/Qwen3.5-0.8B)",
            notes="Default HALE-WAM lift-free native VLM nimbus backbone (configs/nimbus/).",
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
            notes="Default HALE-WAM nimbus_tpv LLM backbone: 135M Llama-arch edge model.",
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
