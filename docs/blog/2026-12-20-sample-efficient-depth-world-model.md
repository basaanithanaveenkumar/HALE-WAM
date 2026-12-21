# Sample-Efficient Depth World Modeling: Spatial Highways, Depth Residuals, and Offline DA3 Precomputation

## Why

In our Stage 2 mid-training run (`configs/master/midtrain.yaml`), the simulator ground-truth sanity check passed with **1.03 cm** error (`depth_action_debug/overhead_cam/gt_sanity_residual_cm = 1.0269 cm`), proving the MuJoCo kinematics, camera calibration, and depth labels are accurate. Yet the world model's **predicted** depth had **515.2 cm** Mean Absolute Error (MAE) (`pred_depth_mae_cm = 515.2002 cm`), causing the depth-action consistency loss to jump from `0.0` to `20.48` and pull the action flow loss *up* from `1.17` to `2.88`.

Asking a Diffusion Transformer (DiT) to synthesize full metric log-depth from pure Gaussian noise conditioned only on a single 512-dimensional vector wastes scarce robot samples re-learning the static table, background, and stands on every frame.

## What

We upgraded HALE-WAM's world model and offline data pipeline to focus learning capacity on what moves and to share one action head across robots with different degrees of freedom (DoF):

- **Present-frame spatial highway** (`DiT.spatial_highway_embed` + zero-initialized gate): injects the current RGB frame's patch tokens directly into the DiT without bottlenecking geometry through a 1-D vector.
- **`depth_residual` target channel** (`enc_depth(t+k) - enc_depth(t)`): lets the model predict *what changed in depth* rather than re-drawing the static background.
- **Temporal Gradient Matching (TGM) loss** (`TemporalGradientMatchingLoss`, inspired by Video Depth Anything, CVPR 2025): penalizes frame-to-frame depth-change mismatch on moving arms and objects.
- **Log-depth clamp before `exp()`**: prevents 4-step MeanFlow overshoots from exploding to 50 m spikes in `decode_depth`.
- **Offline `DA3-SMALL` (Apache-2.0) depth + residual cache**: precomputes `depth_now`, `future_geometry`, `future_depth_residual`, and `future_valid` *before* training starts so the teacher uses **0 MB VRAM** during training.
- **Option A unified action space (`action_dim=36` + `action_dim_mask`)**: pads 20-D egocentric and 14-D ALOHA actions to 36-D (matching `RoboCOIN/Airbot_MMK2_stack_cup`, Apache-2.0) and masks padded dimensions out of the flow loss.
- **TensorBoard diagnostics & 4-stage full-resolution progression film**: high-contrast `inferno` depth maps, multi-frame `add_video` overlays, and a lossless side-by-side 4-stage progression film (`before_pretrain | after_pretrain | after_midtrain | after_rl`).

Measured **baseline** before this change (`outputs/experiments/master_midtrain/tb/20261220_084226`, step 1–858):

| Metric | Baseline | Notes |
| --- | --- | --- |
| `gt_sanity_residual_cm` | `1.03 cm` | Proves FK + calibration + GT depth are accurate |
| `pred_depth_mae_cm` | `515.20 cm` | Dominated by unanchored log-depth `exp()` spikes |
| `loss/loss_depth_action` | `0.00 -> 20.48` | Activated at step 200 before depth converged |
| `loss/action_flow` | `1.17 -> 2.88` | Pulled upward by noisy depth-action gradients |

---

## Intuition First: Why a Highway and a Residual Help

Imagine looking at a photo of a desk with a robot arm and predicting what the desk will look like 0.5 seconds later. Almost nothing changed — the desk surface, the wall, and the camera are in the exact same place. Only the arm moved a few centimeters.

1. **Spatial highway:** Instead of forcing you to describe the whole desk in one sentence (`emb_dim = 512`) and then paint the future depth map from scratch, we hand you a translucent copy of the current frame (`x_highway`) directly on the patch grid, gated by a learned scalar that starts at **zero** so pretrained DiT weights stay intact on step 0.
2. **Depth residual:** Instead of predicting `depth(t + k)` directly, we add a channel for `Δdepth = encode_depth(t + k) - encode_depth(t)`. Every static pixel has target `0.0`, so the model spends its gradient budget on the moving robot and object.
3. **Temporal Gradient Matching (TGM):** If pixel `(x, y)` moves closer by `3 cm` between frame `t` and `t+1`, TGM penalizes any mismatch between the predicted change and the true change, reducing flicker.

```mermaid
flowchart LR
    RGB["Present RGB Frame I(t)"] --> HW["Conv2d Patch Embed + Zero-Init Gate"]
    Noise["Noisy Targets (RGB, depth, depth_residual, normal, flow)"] --> PE["DiT patch_embed"]
    PE --> Add(("+"))
    HW --> Add
    Add --> Blocks["DiT Blocks (adaLN + Context)"]
    Blocks --> Out["Predicted Velocity Field"]
    Out --> TGM["Depth + Depth Residual + TGM Loss"]
```

---

## Offline Precomputation Pipeline (0 MB Teacher VRAM During Training)

Both visual teachers run **offline** before the epoch loop begins and write `fp16` tensors atomically to disk:

```mermaid
flowchart TD
    Data["Dataset (egocentric / airbot_mmk2 / pretrain_mix)"] --> DA3["DA3DepthCache (DA3-SMALL / DA2-Small-hf, Apache-2.0)"]
    Data --> DINO["DinoTargetCache (vit_small_patch14_dinov2)"]
    DA3 --> Disk1["da3_cache/*.pt (depth_now, geom, depth_residual, valid)"]
    DINO --> Disk2["dino_cache/*.pt (patch tokens)"]
    Disk1 --> Free["Release Teachers (0 MB VRAM)"]
    Disk2 --> Free
    Free --> Train["MeanFlow DiT Training Loop"]
```

- **Pretrain Stage 1 (`configs/master/pretrain_stage1.yaml`)**: Human egocentric (`arete-robotics/egocentric-10k-actions`), `action_dim=36` (20-D padded with `action_dim_mask`), `targets: [rgb, depth, depth_residual, dino]`, highest weights on `depth` (`2.0`), `depth_residual` (`2.0`), and `dino` (`2.0`).
- **Pretrain Stage 2 (`configs/master/pretrain_stage2.yaml`)**: `RoboCOIN/Airbot_MMK2_stack_cup` (Apache-2.0, 99 episodes, 67,637 frames at 30 FPS, 4 RGB cameras with `cam_head_rgb` as primary world-model camera, 36-DoF state/action, episode + subtask language annotations), warm-started from Stage 1 with merged LoRA weights.
- **Pretrain Mix (`configs/master/pretrain_mix.yaml`)**: Round-robin interleaved mixture of both datasets using `action_dim_mask` so zero-padded egocentric action dims contribute zero loss.

---

## Debugging in TensorBoard

1. Depth maps switched from `turbo` to high-contrast **`inferno`** so the near robot arms and bar stand out clearly against the table.
2. Each epoch now logs **`depth_action/<cam>/overlay_video`** via `writer.add_video(...)` (`[RGB | GT depth | Pred depth]`) in addition to the 4-row static image grid, depth error map, and robot-vs-depth curve.
3. **`StageProgressionFilm`** records full native-resolution RGB rollouts into `<stage_dir>/stage_rollout.npz` and stitches `before_pretrain | after_pretrain | after_midtrain | after_rl` side-by-side without downscaling quality.

---

## Honest Limits & Open Items

- **No post-change training numbers yet:** All new modules are verified with unit tests and config validation; a fresh `pretrain_stage1 -> pretrain_stage2 -> midtrain` run is needed to measure the new `pred_depth_mae_cm` against the `515.20 cm` baseline.
- **`depth_anything_3` package not installed in `.venv`:** `DA3DepthEstimator` prefers `depth-anything/DA3-SMALL` (Apache-2.0) when installed and currently falls back automatically to `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0) via `transformers`.
- **Pseudo-metric fallback scale:** When falling back to `Depth-Anything-V2-Small-hf`, disparity is linearly mapped to `[0.2, 3.0] m` (relative-to-tabletop pseudo-metric scale). Installing `depth-anything-3` enables native `DA3-SMALL` predictions.
- **Video decoding speed on `Airbot_MMK2_stack_cup`:** The dataset uses AV1-encoded MP4s; offline precomputation caches decoded depth/DINO targets once per window, and local WebDataset conversion avoids re-decoding during epochs.
