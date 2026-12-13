"""A pretrained LLM inside the VLA, adapted with LoRA: what trains, and what it costs.

    python examples/llm_lora_demo.py                          # default: smollm2-135m (~270 MB)
    python examples/llm_lora_demo.py --backbone qwen3-0.6b --r 8
    python examples/llm_lora_demo.py --backbone qwen3-4b --r 16 --alpha 32

The VLA's own decoder is a small from-scratch transformer. ``--llm_backbone <name>`` replaces it
with any of the ~50 causal LLMs in HaleBlocks' registry, including the 2026 vision-language
backbones (Qwen3.5, Gemma 4, Ministral 3, Cosmos-Reason2, LFM2.5-VL, SmolVLM2). LoRA keeps the
pretrained weights fixed and learns low-rank adapters, so a 4B backbone fits on a small GPU.

This script builds the same VLA four ways and prints the parameter counts:

1. ``frozen``: the LLM is read-only; only the VLA's own heads train;
2. ``lora`` with the embedding table and LM head trainable (the default: the new special tokens
   ``<image>``, ``<halo_action>``, ``<state>`` and ``<halo_world_video>`` need their rows);
3. ``lora`` with ``--llm_freeze_embeddings``: no embedding rows, adapters only;
4. ``full``: every LLM weight trains.

Then it runs one forward pass on synthetic images, state and token ids and prints the shapes.
LoRA targets come from the backbone's family (see :func:`get_llm_backbone_spec`): Llama-style
decoders adapt q/k/v/o and the three MLP projections, Phi adapts the fused ones.
"""

from __future__ import annotations

import argparse

import torch

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.halo_vla import HaloVLM


def counts(model: torch.nn.Module) -> tuple[int, int]:
    """``(trainable, total)`` parameters of a built model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def build(backbone: str, **kwargs) -> HaloVLM:
    """The same VLA with ``llm_backbone=backbone`` and the given fine-tuning options."""
    try:
        return HaloVLM(HaloVLMConfig(llm_backbone=backbone, **kwargs))
    except ImportError as exc:  # peft / transformers live in the optional [finetune] extra
        raise SystemExit(
            f"missing optional dependency ({exc.name}); install the fine-tuning extra:\n"
            "    uv sync --extra finetune        # or: pip install -e '.[finetune]'"
        ) from exc


def report(label: str, model: HaloVLM) -> None:
    """One line: trainable share of the whole model, and of the LLM alone."""
    trainable, total = counts(model)
    llm_trainable, llm_total = model.language.llm.parameter_counts()
    print(
        f"  {label:34s} {trainable / 1e6:7.2f}M of {total / 1e6:7.1f}M "
        f"({100 * trainable / total:4.1f}%), LLM {llm_trainable / 1e6:6.2f}M of {llm_total / 1e6:6.1f}M"
    )


def main() -> None:
    from transformers import logging as transformers_logging

    transformers_logging.set_verbosity_error()  # keep the output about this model, not the loader

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backbone", default="smollm2-135m", help="registered backbone name")
    parser.add_argument("--r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA scale")
    args = parser.parse_args()

    from hale_core.nn.llm import get_llm_backbone_spec, list_llm_backbones

    if args.backbone not in list_llm_backbones():
        raise SystemExit(f"{args.backbone!r} is not registered; try one of {list_llm_backbones()[:8]} ...")
    spec = get_llm_backbone_spec(args.backbone)
    print(
        f"1. {args.backbone}: {spec.family}, {spec.params_b:.2f}B language parameters, "
        f"{spec.modality}, attention {spec.attention}"
    )
    print(f"   LoRA targets ({len(spec.lora_targets)}): {', '.join(spec.lora_targets)}")
    print(f"   paper: {spec.paper or 'see the model card'}")

    lora = dict(llm_lora_r=args.r, llm_lora_alpha=args.alpha)
    print("2. what trains, for the same VLA")
    report("LLM frozen", build(args.backbone, llm_finetune="frozen"))
    report("LoRA + embeddings (default)", build(args.backbone, llm_finetune="lora", **lora))
    report("LoRA, embeddings frozen", build(args.backbone, llm_finetune="lora",
                                            llm_lora_train_embeddings=False, **lora))
    print("   LLM full fine-tune trains every one of those language weights.")

    print("3. one forward pass with the LoRA model (synthetic batch)")
    model = build(args.backbone, llm_finetune="lora", **lora)
    config = model.config
    model.eval()
    ids = torch.tensor(
        [[config.image_token_id, config.image_token_id, 1, 2, config.action_token_id,
          config.state_token_id, 3, config.world_video_token_id]]
    )
    with torch.no_grad():
        logits, action_h, _, world_h = model(
            torch.randn(1, 2, 3, config.img_size, config.img_size), ids, torch.ones_like(ids),
            torch.randn(1, 1, config.state_dim),
        )
    llm_dtype = next(model.language.llm.parameters()).dtype
    print(
        f"  logits {tuple(logits.shape)} (vocab {config.vocab_size}), action hidden "
        f"{tuple(action_h.shape)}, world-video hidden {tuple(world_h.shape)}"
    )
    print(f"  LLM weights are {llm_dtype}; the bridge and the action / video heads stay float32")

    print("4. train it")
    print(
        f"  hale-wam-train --dataset droid --droid_data_root /data/droid_100 \\\n"
        f"      --llm_backbone {args.backbone} --llm_finetune lora "
        f"--llm_lora_r {args.r} --llm_lora_alpha {args.alpha}"
    )


if __name__ == "__main__":
    main()
