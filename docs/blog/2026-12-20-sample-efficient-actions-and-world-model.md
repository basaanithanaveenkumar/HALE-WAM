# Sample-Efficient Actions & World Model Diagnostics

## Why

In our initial `pretrain_mix` run (`outputs/experiments/master_pretrain_mix`, 2 epochs, 1,000 optimizer steps with `batch_size=1, grad_accum_steps=4`), three concrete bottlenecks hurt both world-model predictions and action chunks:

1. **Temporal RGB loss exploded (`0.0 → 1.7971`):** `F_func_temporal` penalized differences between consecutive *raw predicted velocity* fields instead of clean frame differences against ground truth.
2. **Unnormalized actions & dimension collision:** Raw joint angles and hand poses with arbitrary offsets were fed directly into flow matching, and `egocentric` (20-D human hand) overlapped `airbot_mmk2` (36-D robot joints) on dimensions `0..19`.
3. **Cramped rollout diagnostics:** Panel 2 squished RGB and depth into a single `224×224` tile, Panel 4 omitted the action horizon in seconds and per-dim error, and `DINO Head 1/2/3` hid the fact that the maps came from the Vision-Language Model (VLM) vision encoder.

## What

Without adding RGB residual prediction (only depth uses `depth_residual`), we landed:

- **Clean-estimate `F_func_temporal`:** Matches `est_rgb[:, 1:] - est_rgb[:, :-1]` against `target_rgb[:, 1:] - target_rgb[:, :-1]`.
- **Unfrozen projector + longer pretrain budget:** `projector.finetune: true` (keeping the Vision Transformer frozen to save VRAM), `epochs: 6`, `grad_clip: 5.0`, `rgb_flow_weight: 0.5`, and `dit.num_sample_steps: 8` in `configs/master/pretrain*.yaml`.
- **Offline `ActionStateNormalizer`:** Per-dataset quantile (`[-1, 1]`) and z-score statistics saved to JSON.
- **Disjoint 70-D `EmbodimentSlots`:** `egocentric -> [0:20]`, `airbot_mmk2 -> [20:56]`, `simulation_bc -> [56:70]` with `action_dim_mask` selecting the active slot (graceful fallback on legacy `14/20/36-D` configs).
- **Opt-in flags (disabled by default):** `delta_actions_enabled: false` and `action_smoothness_weight: 0.0`.
- **Wider `1680×960` `ModelViewFilm`:** 3 separate un-squished tiles in Panel 2 (`Generated RGB | Generated Depth | Ground Truth`), action horizon in seconds (`next 16 steps · 1.07 s horizon @ 15 Hz`) with per-dim MAE and x-axis time ticks in Panel 4, and `VLM Head 1/2/3 (DINO-style)` labels in `AttentionRolloutVideo`.

## How Disjoint Slots Work

```mermaid
flowchart LR
  E["Egocentric Hand (20-D)"] --> S0["Slots 0..19"]
  A["Airbot MMK2 (36-D)"] --> S1["Slots 20..55"]
  M["MuJoCo ALOHA 2 (14-D)"] --> S2["Slots 56..69"]
  S0 & S1 & S2 --> U["Unified 70-D Action Vector + action_dim_mask"]
```

## Honest Limits

- Existing `36-D` checkpoints (like `outputs/experiments/master_pretrain_mix/navik_vla_best.pt`) keep their saved `run_config.yaml` when inspected; the new `70-D` disjoint slots and `projector.finetune: true` apply to freshly launched runs.
- `ActionStateNormalizer` provides offline fit/save/load utilities; wiring dataset-specific stats files into live streaming loaders happens once offline stats are generated for each dataset.
- Full RGB visual sharpness and task accuracy still depend on running the full `pretrain_mix → midtrain → ppo` pipeline with the higher optimizer-step budget.
