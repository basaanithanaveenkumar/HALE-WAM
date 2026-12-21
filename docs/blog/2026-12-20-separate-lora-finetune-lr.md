# Separate Lower Learning Rate for LoRA Finetuning Blocks

## Why

In HALE-WAM, the model trains two very different kinds of parameters at the same time:

1. **Freshly initialized / task-specific heads** (`flow_matching_action_decoder` I/O projections, `meanflow_visual_predictor` DiT world model, `state_encoder`) that need a normal learning rate (`lr: 8.0e-5` to `1.0e-4`) to learn quickly from scratch or adapt to new modalities.
2. **Pretrained LLM LoRA adapters** (`lora_A`, `lora_B`) attached to `qvac/VisionPsy2-490M`, which already encode useful multimodal reasoning and only need gentle updates.

Using the same high learning rate for both risks destabilizing the LoRA adapters or erasing pretrained knowledge during mid-training.

## What

We added a configurable **`train.finetune_lr`** (`--finetune_lr`) parameter that assigns a separate, lower learning rate strictly to **`lora_*`** finetuning parameters across both `MuonWithAuxAdamW` and `AdamW` / `Adam` / `SGD`:

- **Default (`null`)**: falls back to `train.lr` with zero behavior change.
- **Master configs**: set `train.finetune_lr: 2.0e-05` in [pretrain.yaml](../../configs/master/pretrain.yaml) (`0.2×` of `1.0e-4`) and [midtrain.yaml](../../configs/master/midtrain.yaml) (`0.25×` of `8.0e-5`).
- **Scheduler compatible**: `CosineAnnealingLR` decays both groups proportionally from their own initial learning rates, maintaining `finetune_lr < lr` throughout training.

```mermaid
flowchart LR
    Params["Trainable Parameters"] --> Split{"Parameter Name\ncontains 'lora_'?"}
    Split -->|"No (heads, projector, etc.)"| Normal["Normal Group\nlr = train.lr (e.g. 1e-4 / 8e-5)"]
    Split -->|"Yes (lora_A, lora_B)"| FT["LoRA Finetune Group\nlr = train.finetune_lr (e.g. 2e-5)"]
    Normal --> Opt["MuonWithAuxAdamW / AdamW / Adam / SGD"]
    FT --> Opt
    Opt --> Sched["CosineAnnealingLR\n(proportional decay per group)"]
```

---

## Honest Limits & Open Items

- **Strictly `lora_*` parameters (Option 2):** Non-LoRA trainable layers (such as the vision projector and bridge projections) still use `train.lr`.
- **Single flat ratio:** Layer-wise learning-rate decay is intentionally out of scope.
- **End-to-end gain not measured yet:** Verified by unit tests covering `MuonWithAuxAdamW`, `CosineAnnealingLR`, `AdamW`, and config loading; compare validation/midtrain loss curves in a future run.
