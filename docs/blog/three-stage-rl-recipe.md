# From Egocentric Video to Clipped PPO: The HALE-WAM Recipe

> **Rendered HTML post with embedded figures & side-by-side layout:** [`project-page/blog/three-stage-rl-recipe/index.html`](../../project-page/blog/three-stage-rl-recipe/index.html)  
> **Multi-stage checkpoints & configs:** [huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer](https://huggingface.co/naveenkumarbasaanitha/hale-wam-tpvformer)

---

## 1. Why One Loss Function Is Not Enough

Human egocentric manipulation videos contain rich hand-object motion and language descriptions but zero robot joint actions. Simulator trajectories provide exact joint states, depth, and kinematics (`meta/kinematics.npz`), but limited visual diversity. HALE-WAM separates these gradient sources across four stages sharing one causal trunk (`NavikVLM` in `src/Navik_VLA/models/navik_vla/navik_vlm.py`):

1. **Stage 1 — Egocentric pretraining (`configs/master/pretrain.yaml`):** Streams human hand manipulation (`jesbu1/egodex_rfm`). Trains language cross-entropy and the 4-step MeanFlow DiT future-frame predictor. Because this stream carries no action vectors, seeing `no <halo_action> token in this batch: no action loss` in debug logs is expected behavior.
2. **Stage 2 — Simulation mid-training (`configs/master/midtrain.yaml`):** Trains on MuJoCo episodes with depth maps and `meta/kinematics.npz` from `hale-wam-sim-replay`, activating continuous flow-matching action decoding and `depth_action_consistency`.
3. **Stage 3 — Embodiment fine-tuning (`configs/master/finetune.yaml`):** Adapts LoRA layers, tri-plane projectors, and heads to a per-robot Hub stream (`--hf_robot aloha` or `g1`).
4. **Stage 4 — Closed-loop RL post-training (`configs/rl/bimanual.yaml`, `configs/rl/vlm_ppo_sim_height_small.yaml`):** Runs direct closed-loop rollouts inside MuJoCo via clipped PPO (or GRPO) with **`bc_warm_start: false`** (no Behavior Cloning warm-start stage as part of the RL recipe).

---

## 2. Architecture, Parameter Budget, and Inference Latency

```text
images [B, T, 3, 224, 224]
  └─▶ fastvit_t8 (frozen, 3.17M)           # 2D spatial patches
        └─▶ tpvformer (trainable, 1.33M)    # 3D XY / XZ / YZ tri-planes
              └─▶ triplane_projectors (0.79M) + plane_type_embeddings
                    └─▶ LiquidAI/LFM3-1.7B-Base (LoRA, 280.35M trainable / 1,747.01M total)
                          ├─▶ flow_matching_action_decoder (3.21M, 24 ODE steps)
                          └─▶ meanflow_visual_predictor (43.04M DiT, 4 sample steps)
```

![Parameter and Inference Latency Breakdown](../../project-page/blog/three-stage-rl-recipe/figures/parameter_and_latency_budget.webp)

- Switching default vision backbone from `google/siglip-base-patch16-224` (`92.88M` frozen, `1,888.76M` total / `329.22M` trainable = `17.4%`) to `fastvit_t8` (`3.17M` frozen, `1,798.80M` total / `328.97M` trainable = `18.3%`) trims ~90M frozen parameters while keeping `TPVFormer` trainable (`1.33M`).
- On a 2-step Stage 1 MPS smoke run (`egocentric`, batch=1, `fastvit_t8`), Epoch 1 completed with `Step 1 lang=5.1257 vis=2.1640`, `Step 2 lang=3.6079 vis=2.7528` (`avg total=24.0342`, `257.9s`).
- Profiling `hale-wam-profile --config configs/master/pretrain.yaml --inference-only` (SigLIP variant, batch size 1, Apple M4 MPS, excluding training-only depth consistency) measured **`1,349.68 ms`** end-to-end (`2,634.611 GFLOPs`, `924` matmuls): `model.language` takes **`974.12 ms`** (`72%`) while `spatial_lifter` (`TPVFormer`) takes **`51.44 ms`** (`3.8%`).

---

## 3. Three Bugs Caught in Live Runs

1. **`PromptEncoder` truncated `<halo_action>` at `max_seq_len=128`** (`src/Navik_VLA/rl/policy/prompt_encoder.py`): Full ALOHA instructions pushed `<halo_action>` beyond token 128 (`in_ids: 0`), crashing `HaleTrunk` with `NoneType` subscripting. Fixed by raising `max_seq_len=512` and asserting `<halo_action>` token presence (`tests/ai_generated/rl/vlm_ppo/test_trunk_and_plots.py`).
2. **Mean-pooling collapsed spatiotemporal video tokens before MeanFlow DiT** (`NavikVLM.forward` + `pool_past_frame_embeddings_for_visual_dit`): `mean(dim=2)` collapsed `[B, N_img, P, D]` down to `[B, D]`. Replaced with `spatiotemporal_frame_context_for_visual_dit`, preserving `[B, N_img * P, D]` with learned sinusoidal `_frame_pos_embedding` and `_mean_lifting_metrics`.
3. **MPS SVD threadgroup fallback** (`src/Navik_VLA/nn/lifting/lifting_metrics.py`): `torch.linalg.svdvals` exceeded Apple MPS `32768`-byte threadgroup limits (`737280 > 32768`). Offloaded detached metric tensors to CPU when on `mps`.

---

## 4. Stage Summary

| Stage | Config | Data | Active Heads | Key Settings |
|---|---|---|---|---|
| 1. Pretrain | `configs/master/pretrain.yaml` | `jesbu1/egodex_rfm` | Language CE + MeanFlow DiT | `fastvit_t8`, `tpvformer`, `LFM3-1.7B-Base` LoRA, `bfloat16` |
| 2. Midtrain | `configs/master/midtrain.yaml` | MuJoCo depth + `kinematics.npz` | Language + MeanFlow + Action Flow + Depth Consistency | `init_from` Stage 1; 24 action ODE steps |
| 3. Finetune | `configs/master/finetune.yaml` | `aloha` or `g1` HF stream | All heads adapted | `init_from` Stage 2; `--hf_robot` target |
| 4a. RL (Carry-Bar) | `configs/rl/bimanual.yaml` | Live MuJoCo closed-loop rollouts | Direct PPO (60 × 32 eps; `bc_warm_start: false`) | `clip=0.2`, `target_kl=0.03`, `clip_vloss=True`, `ent_coef=0.005` |
| 4b. RL (Bar-Lift) | `configs/rl/vlm_ppo_sim_height_small.yaml` | MuJoCo Bar-Lift + `HaleTrunk` | Direct Stabilized PPO (8 iters; `bc_warm_start: false`) | `baseline_score=0.0`, `lr=5e-6`, `target_kl=0.012`, `critic_warmup=5`, `initial_std=0.05` |

---

## 5. MuJoCo BC vs PPO Rollouts (`rollout_task.gif`, `quadrant.gif`, `rollout_model_view.gif`)

Every epoch and evaluation run now emits all three GIFs by default. In `rollout_task.gif`, **Upper 2 quadrants = Behavior Cloning** and **Bottom 2 quadrants = After RL PPO**.

### Task 1: Bimanual Carry-Bar (`configs/rl/bimanual.yaml`)
- **BC (`bc.pt`, 100 epochs over 300 demos):** `95.0%` success over 40 evaluation episodes (`118` steps).
- **After Clipped PPO (`rl.pt`, 60 iters × 32 eps):** **`100.0%`** success over 40 evaluation episodes (`118` steps; `outputs/bimanual/results.json`: `judge_score 0.9423 → 0.9548`, `max_lift 9.8 cm → 8.7 cm`).

![Bimanual Carry-Bar 4-Quadrant Comparison](../../project-page/blog/three-stage-rl-recipe/figures/bimanual_rollout_task.gif)
![Bimanual Carry-Bar Telemetry Quadrant](../../project-page/blog/three-stage-rl-recipe/figures/bimanual_quadrant.gif)
![Bimanual Carry-Bar 3D Model View](../../project-page/blog/three-stage-rl-recipe/figures/bimanual_model_view.gif)

### Task 2: ALOHA Bar-Lift (`configs/rl/vlm_ppo_sim_height_small.yaml`)
- Using `HaleTrunk` + `SimHeightJudge` (`Spearman ρ = 0.984`, `AUC = 1.0`): **Before PPO (BC) `100%` (`12.9 cm`) → After PPO (RL) `100%` (`11.2 cm`)**, keeping exploration between `50%` and `100%` across all 8 iterations.

![ALOHA Bar-Lift 4-Quadrant Comparison](../../project-page/blog/three-stage-rl-recipe/figures/barlift_rollout_task.gif)
![ALOHA Bar-Lift Telemetry Quadrant](../../project-page/blog/three-stage-rl-recipe/figures/barlift_quadrant.gif)

---

## 6. Why PPO Collapsed Before It Worked

![PPO Stability Ablation](../../project-page/blog/three-stage-rl-recipe/figures/ppo_stability_ablation.webp)

| Run | Probe Fidelity | Rollout Trajectory | Before PPO | After PPO / GRPO | Finding |
|---|---|---|---|---|---|
| `vlm_ppo_small` (`LFM3-VL-2B` digit softmax) | `ρ = −0.280`, `AUC = 0.195` | Reward inverted vs lift height | `1.7 cm` | `0.0 cm` | Zero-shot VLM digit score preferred rest frames |
| `vlm_grpo_small` | — | `16.7%` @ iter 1 → `ref_kl=0.5008` @ iter 3 | — | Diverged | Drifted past KL budget |
| Unadjusted `SimHeightJudge` (`baseline=0.40, lr=3e-5, kl=0.025, warmup=2`) | `ρ = 0.984`, `AUC = 1.000` | `[25%, 0%, 0%, 0%, 0%, 0%]` | `100%` (`12.9 cm`) | `0%` (`0.0 cm`) | `critic_loss=13.5` + negative baseline collapsed BC |
| **Stabilized `SimHeightJudge`** (`baseline=0.0, lr=5e-6, kl=0.012, warmup=5, std=0.05`) | `ρ = 0.984`, `AUC = 1.000` | `[75%, 50%, 75%, 75%, 100%, 75%, 75%, 75%]` | `100%` (`12.9 cm`) | **`100%` (`11.2 cm`)** | Zero baseline + 5-iter warmup + tight KL preserved BC |

---

## 7. Reproduce

```bash
make trace CONFIG=configs/master/pretrain.yaml
make master ROBOT=aloha
make profile
make vlm-ppo-solve
uv run --no-sync hale-wam-bimanual --config configs/rl/bimanual.yaml all
make test
```

### Open gaps
1. Zero-shot `LFM3-VL-2B` reward scoring still fails (`ρ = −0.280`) without goal-conditioned prompting or trained preference pairs.
2. ALOHA Bar-Lift BC already achieved `100%` on the fixed single seed; multi-seed randomized workspace evaluation is needed to quantify PPO uplift above BC.
3. End-to-end M4 MPS inference (`1,349.68 ms` for SigLIP, ~`0.74 Hz`) remains too slow for real-time 10–50 Hz physical deployment without quantization or chunk caching.
