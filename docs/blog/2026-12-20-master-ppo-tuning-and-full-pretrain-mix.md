# Master PPO Tuning, 70-D ALOHA RL Alignment, and 100% + 100% Pretrain Mix

## Why

Two problems blocked clean end-to-end training across all three Master stages (`pretrain_mix -> midtrain -> ppo`):

1. **Pretrain mix only used `8,000` samples (`4,000 + 4,000`):** At ~325k frames in `arete-robotics/egocentric-10k-actions` and ~67.6k frames in `RoboCOIN/Airbot_MMK2_stack_cup`, capping `max_samples: 8000` left most of both datasets unseen while also leaving `CosineAnnealingLR` tied to capped batch counts.
2. **RL PPO had both a `70-D` slot bug and unstable hyperparameters:** `midtrain.yaml` packs ALOHA 2's 14-D states and actions into **`[56:70]`**, yet `HaleTrunk` shrank `state_dim` back to `14` (breaking `state_encoder` weight loading) and `FlowActor` sliced `chunk[:, 0, :14]` (reading the **egocentric hand** slot `[0:14]`). Meanwhile `ppo.yaml` used `lr=5e-5`, `target_kl=0.03`, `critic_warmup=3`, `baseline_score=0.3`, and zero-shot `vlm_rating` — the exact settings that previously collapsed Bar-Lift PPO (`100% -> 0%`).

## What

1. **100% + 100% Full-Dataset Mixing (`configs/master/pretrain_mix.yaml`):**
   - Set `max_samples: null` so `PretrainMixDataset` streams **100% of `arete-robotics/egocentric-10k-actions`** + **100% of `RoboCOIN/Airbot_MMK2_stack_cup`**.
   - Added cached metadata-based `__len__()` on `StreamingEgocentricDataset` and `AirbotMMK2Dataset` so `CosineAnnealingLR` paces across the full epoch without streaming upfront.

2. **70-D ALOHA `[56:70]` RL Alignment & `sim_height` Tuned `configs/master/ppo.yaml`:**
   - Updated `HaleTrunk` to preserve `70-D` `state_encoder` dimensions and pack 14-D ALOHA observations into `[56:70]` (returning `emb_dim + 14` for the Critic).
   - Updated `FlowActor` to read ALOHA's `[56:70]` slot via `EmbodimentSlots.slice_for("aloha", ...)` (with `[0:14]` legacy fallback) and increased default integration steps (`4 -> 12`).
   - Restored `targets: [rgb, dino, depth, depth_residual, normal, optical_flow]` in `configs/master/midtrain.yaml` and persisted `VlmPpoPipeline` logs to `outputs/experiments/master_ppo/train.log`.
   - Tuned `configs/master/ppo.yaml` with `judge.name: sim_height`, `baseline_score: 0.0`, `lr: 8.0e-06`, `critic_lr: 0.002`, `critic_warmup: 5`, `clip: 0.15`, `target_kl: 0.012`, `ent_coef: 0.001`, `episodes_per_iteration: 12`, `batch_size: 120`, `iterations: 40`, `max_steps: 120`, `initial_std: 0.05`, and `max_log_std: -1.2`.

```text
midtrain (70-D checkpoint)
   ├── state [14] ──► EmbodimentSlots.pack("aloha", 70) ──► [56:70] ──► NavikVLM state_encoder (70-D)
   └── FlowActor chunk [B, 16, 70] ──► [:, 0, 56:70] ──► 14-D ALOHA control ──► MuJoCo hurdle_transfer
```

## Verification & Honest Limits

- Unit tests in `tests/unit/rl/test_master_ppo_and_70d_slots.py`, `tests/unit/training/`, and `tests/ai_generated/unit/training/test_muon_optimizer.py` verify schema validation, `[56:70]` slot routing, and config tuning.
- Live 40-iteration convergence on `master_ppo` requires first running Stage 1 (`pretrain_mix.yaml` 100%+100%) and Stage 2 (`midtrain.yaml`) end-to-end with `bash scripts/train_all/run_all.sh`.
