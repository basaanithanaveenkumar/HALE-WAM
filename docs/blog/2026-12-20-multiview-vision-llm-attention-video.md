# Multi-View Vision, DINO-Head, and LLM Action-to-Image Attention Rollout Video

## Why

Scalar losses and depth residuals tell us *whether* a robot policy is improving, but they do not show *where* the model is looking across camera views when it reads a language instruction and chooses an action. During multi-camera bimanual manipulation (e.g., ALOHA `overhead_cam` + wrists or Airbot MMK2's 4 cameras), we want one synchronized video at the end of every training stage that shows:

1. Which objects the vision encoder focuses on (image-style mean attention overlay).
2. Whether distinct attention heads specialize on separate objects like the orange bar, left gripper, and right gripper (DINO-style multi-head maps).
3. Whether the language backbone's `<halo_action>` decision token aligns with the right part of the scene (`LLM <action> -> Img`).

## What

We added **`AttentionRolloutVideo`** ([attention_rollout_video.py](../../src/Navik_VLA/visualization/attention_rollout_video.py)), a post-training visualization generator wired into `lean_trainer.py` alongside `EpochVisualizer` and `StageProgressionFilm`:

- Generates **`attention_rollout.gif`** (and **`.mp4`** when `ffmpeg` is available) automatically at the end of training with zero overhead during training epochs.
- Shows a top text banner containing `Stage | Dataset | Frame t/T`, the decoded **Prompt**, and the model's **Reasoning / Answer**.
- Renders one row per camera view with 6 panels side-by-side:
  `[Raw RGB | Vision Mean Attn | DINO Head 1 | DINO Head 2 | DINO Head 3 | LLM <action> -> Img]`.
- Automatically updates the 4-stage full-resolution **`stage_progression.gif`** (`before_pretrain | after_pretrain | after_midtrain | after_rl`) at the end of training whenever stage recordings exist.

---

## Does Visualizing LLM Attention Make Sense in Hybrid Backbones?

Not all attention matrices in a modern Vision-Language Model (VLM) are equally useful:

- **Vision encoder (Yes):** Both the global mean-token attention map and the 3 DINO-style peak-token head maps directly reveal spatial grounding on tools, bars, cups, and stands.
- **LLM text-to-text attention (Usually noisy):** Grammar/formatting tokens attend strongly to each other and obscure robot perception.
- **LLM `<halo_action>` → image attention (Yes):** Asking where the action token queries the visual patch grid reveals whether the decision head reads the relevant end-effector and target object. Because `qwen3_5` mixes linear-attention layers (no dense attention matrix) with full self-attention layers, `AttentionRolloutVideo` computes cosine similarity between the `<halo_action>` hidden state and the visual patch tokens — making it work reliably under SDPA and linear attention alike.

```mermaid
flowchart LR
    Batch["Final Training/Eval Batch\n(multi-camera frames + prompt + state)"] --> ViT["Vision Encoder\nSpatial Patch Grid"]
    Batch --> LLM["VLM / LLM Forward\n<halo_action> hidden state + text answer"]
    ViT --> Mean["Vision Mean Attn\n(global query)"]
    ViT --> Heads["DINO-style 3 Peak Heads\n(channel-split queries)"]
    ViT --> Cross["LLM <action> -> Img\n(cosine similarity heatmap)"]
    LLM --> Cross
    Mean --> Video["attention_rollout.{gif,mp4}\nTop banner: Prompt + Reasoning/Answer"]
    Heads --> Video
    Cross --> Video
```

---

## Honest Limits & Open Items

- **Cosine-similarity proxy for `<halo_action> -> Img`:** Because PyTorch SDPA and `qwen3_5` linear-attention layers do not materialize full attention weights without slowing down inference, the rightmost panel uses projected hidden-state-to-patch similarity (and falls back to patch-norm saliency if the hidden width does not match the spatial feature width).
- **No reference screenshot match yet:** The macOS desktop screenshot referenced during design was not accessible from the Linux workspace; if you want a custom panel layout matching that screenshot, drop it into `docs/` and we can adjust the grid spacing.
- **End-of-training only:** No attention videos are rendered mid-epoch so training throughput is unaffected.
