# Depth and normal world-model targets

The world model predicts the future **geometry** of the scene by default: how far away every pixel
is (depth) and which way every surface faces (normals). Colour (RGB) is predicted only when a
configuration asks for it. Depth and normals describe the layout and the motion of objects
without lighting and texture, so they are a more direct signal for dynamics.

Beginner-friendly walkthrough with interactive figures: the project page's blog post,
`project-page/blog/sharp-geometry/`.

```mermaid
flowchart LR
    V[video frame 224 px] --> T["teacher: Depth Anything 3 at 2x<br/>+ median-pick shrink"]
    T --> C[(geometry cache on disk)]
    C --> D[DROIDDataset: future_geometry, future_valid]
    V --> D
    D --> W["DiT, channels per world_model.targets, MeanFlow"]
    W --> L1[flow loss]
    W --> L2["GeometryLoss: depth, normals, multi-scale slopes"]
```

## Choosing the targets

| `model.world_model.targets` | Channels | Needs labels | Conditioned on |
|---|---|---|---|
| `[depth, normal]` (default) | 4 | yes | the last observed camera frame, for every predicted frame |
| `[rgb, depth, normal]` | 7 | yes | the last observed frame, then each predicted RGB frame |
| `[rgb]` | 3 | no | the last observed frame, then each predicted frame |

Any non-empty subset works (`[depth]` alone, for example); channels are always stacked RGB,
depth, normals (`models/visual_prediction/world_model_targets.py`).

- **Datasets without labels.** EO, MoMa and language dreaming have no depth labels. Configs that
  train on them set `targets: [rgb]` (`configs/base.yaml` does, so everything inheriting it does).
  Training stops with an explanation if a configuration asks for depth or normals on data that
  has no labels.
- **RGB runs do not label.** `data.droid.geometry_cache_dir` is only used when the targets include
  depth or normals.
- **Old checkpoints** remember their targets: a checkpoint from before this change loads as
  `[rgb]`, or `[rgb, depth, normal]` if it was trained with the old `geometry: true`.
- **Token width.** The DiT turns each `patch x patch` block of every channel into one token. With
  8 x 8 patches and 256-wide tokens, `[depth, normal]` is 8 x 8 x 4 = 256 values: it fits exactly.
  Seven channels (448) do not, which is what limited the first run below; the DiT warns when a
  patch does not fit its token.

## Ground truth: the label pipeline (`data_gen/`)

The teacher is not trained and never runs in the training loop. When `DROIDDataset` is built with
a `geometry_cache_dir`, every video without labels is labelled once (checked against the video's
modification time); later runs read the same files. Labels of different teachers or tilings are
kept apart by their file names.

| `data.droid.geometry_teacher` | Licence | Depth | Normals |
|---|---|---|---|
| `da3` (default) | Apache-2.0 (code and the two models used) | DA3Metric-Large, metres via the focal length estimated by DA3-Base | from the depth (below) |
| `moge2` | code MIT, **weights CC BY-NC-SA 4.0**: non-commercial only | MoGe-2 ViT-L | predicted directly |

The MoGe-2 weights are no longer served by Hugging Face; `moge2` loads a copy downloaded earlier
and logs the licence. Depth Pro (Apple) was not used: its weights are research-only.

What makes the `da3` labels sharp (ideas from Depth Pro, Bochkovskii et al., 2024; our code):

1. **Look closer.** Both DA3 networks see the frame at 2x (448 px).
2. **Shrink without inventing depths** (`data_gen/geometry/edge_preserving_downsampler.py`): each
   2 x 2 block keeps its pixel closest to the block's median log-depth, instead of the average
   that would place a "flying pixel" between foreground and background.
3. **Edge-aware normals** (`data_gen/geometry/depth_normal_estimator.py`): each pixel takes,
   along each image axis, the one-sided difference with the smaller depth jump, so normals at an
   edge come from the pixel's own surface.
4. **Optional zoomed tiles** (`data.droid.geometry_tile_scale: 2`,
   `data_gen/teachers/tiled_geometry_teacher.py`): overlapping tiles of the 2x frame, each aligned
   to the whole-frame answer by least squares on log-depth and blended with border-fading weights.
   Off by default (see the numbers below).

About 0.8 s per frame on an Apple M4 GPU (the 166-frame DROID episode in about 2 minutes).

### Measured on simulator frames with exact depth

`hale-wam-teacher-benchmark` renders ALOHA and G1 scenes of the generator, takes the renderer's
depth (normals from it with the true focal length), and scores each setup. 16 frames per robot,
seed 1, Apple M4. Edge F1 is Depth Pro's boundary F1 (`metrics/geometry/boundary_f1.py`); depth
error is abs-rel after median scaling.

| Setup | ALOHA depth F1 | G1 depth F1 | ALOHA depth err | ALOHA normal F1 | ALOHA normal deg | G1 normal deg | s / frame |
|---|---|---|---|---|---|---|---|
| DA3 at 224 px | 0.224 | 0.454 | 0.170 | 0.265 | 23.5 | 14.5 | 0.3 |
| **DA3 at 2x + median pick** (default) | **0.401** | **0.525** | 0.242 | **0.331** | 21.0 | 14.5 | 0.8 |
| DA3 at 2x + tiles | 0.486 | 0.324 | 0.238 | 0.332 | 24.0 | 26.5 | 13 |
| MoGe-2 (reference, non-commercial) | 0.617 | 0.433 | 0.166 | 0.347 | 9.4 | 15.1 | 3 |

- The 2x pass sharpens depth edges on both robots and normal edges on both (G1 normal F1 0.235 to
  0.300), at the cost of a larger average depth error.
- Tiles help ALOHA's depth edges and hurt G1's, at 15 times the cost: off by default.
- Depth-derived normals stay far behind MoGe-2's direct normals (21.0 vs 9.4 degrees on ALOHA). A
  bilateral plane fit over 3 x 3 to 9 x 9 same-surface neighbours did not help (22.4 to 23.5
  degrees): the error is in the shape of DA3's depth, not pixel noise.
- On the DROID episode (no ground truth) DA3's and MoGe-2's depth edges agree at F1 0.36.

## Losses

All are computed on the clean estimate `z_r + (1 - r) * u`, on samples with `r = t`, and only on
pixels the teacher trusts (`future_valid`). Terms of a target that is not predicted are zero.

| Term | Definition | Config (`model.world_model.`) |
|---|---|---|
| flow | MeanFlow error; with RGB next to geometry, RGB is weighted down | `rgb_flow_weight` |
| depth | L1 on log-depth, plus L1 on its spatial gradient | `depth_loss_weight` |
| depth multi-scale | L1 on first and second derivatives (Laplacian) at 4 scales, Depth Pro's derivative loss | `depth_multiscale_weight`, `multiscale_levels` |
| normal | `1 - cos` to the teacher normal | `normal_loss_weight` |
| normal multi-scale | L1 on the normals' first derivatives at the same scales, so creases stay sharp | `normal_multiscale_weight` |
| consistency | normals derived from the predicted depth agree with the predicted normals (both predicted) | `consistency_loss_weight` |

Depth is predicted as `(log(metres) - 0.5) / 0.6` so its range matches the RGB channels.

## Use

```bash
git submodule update --init ext_pkgs/Depth-Anything-3 ext_pkgs/mujoco_menagerie
uv pip install --no-deps -e ext_pkgs/Depth-Anything-3 && uv pip install omegaconf addict einops
hale-wam-train --config configs/droid/droid_one_episode.yaml --seed 0        # depth and normals
PYTHONPATH=outputs/data/sim_code/pylib:src hale-wam-teacher-benchmark --setups da3 da3_2x da3_tiled
```

`predict_visual_future(...)` returns one entry per target: `rgb`, `depth` (metres), `normal`.

## Limits

- DROID/LeRobot data only; the EO and MoMa loaders do not carry labels.
- The frames are resized to a square, so the teacher sees the squashed image the model sees; its
  metric scale is approximate. Relative depth and normals are what the loss relies on.
- Language dreaming draws pictures and needs `targets: [rgb]`.

## Short run with the new default (depth and normals, DA3 labels)

`configs/droid/droid_one_episode.yaml`, seed 0, 20 epochs (640 steps, 28 minutes, Apple M4). Logged
depth loss 0.42 to about 0.08, depth multi-scale term 1.29 to about 0.22; normal terms 0.24 to
about 0.15, noisy. Scored on 24 moments x 5 future frames against the DA3 labels:

| | depth abs-rel | normal error |
|---|---|---|
| model, 4 MeanFlow steps | 0.181 | 55.9 deg |
| copy the current frame's labels (nothing moves) | 0.074 | 14.4 deg |

Everything trains together, but after 640 steps the model does not beat the copy baseline; the
RGB run of the technical report needed about 8,000 steps. A longer run is the next step.

## Result of the first run (7 channels, MoGe-2 labels, one DROID episode, seed 0)

`configs/droid/droid_one_episode_geometry.yaml` reproduces it.


`hale-wam-geometry-study` samples every checkpoint with 4 MeanFlow steps, from the same noise, on
6 moments x 3 noise draws x 4 frames (72 frames), and scores RGB against the recorded frame and
depth and normals against the teacher.

| Model | RGB PSNR (dB) | Depth abs-rel | Normal error (deg) |
|---|---|---|---|
| RGB-only MeanFlow baseline, epoch 250 | 23.30 ± 0.18 | - | - |
| Geometry, epoch 16 | 12.56 | 0.238 | 53.7 |
| Geometry, epoch 63 | 15.34 | 0.117 | 48.3 |
| Geometry, epoch 125 | 15.47 | 0.070 | 47.2 |
| Geometry, epoch 250 | 15.51 ± 0.02 | 0.063 | 46.6 |

**The run does not show a gain; its RGB is 7.8 dB worse.** Depth is learned (6 % relative error to
the teacher); normals are not (47 degrees).

The cause is the configuration, not the idea. The run used the one-episode DiT, whose tokens are
256 wide with 8 x 8 patches. A patch of 7 channels holds 8 x 8 x 7 = 448 values, more than a token
can carry, so the network cannot pass all of the noise through to cancel it. It kept the channels
with the largest loss weight (depth) clean, and RGB and normals keep a grain that more steps do not
remove (RGB stays at 15.5 dB from 1 to 32 steps, MeanFlow or Euler). The RGB-only model's
8 x 8 x 3 = 192 values fit. The DiT now logs a warning when a patch does not fit its token.

A fair rerun needs tokens of at least 448, which also makes the model bigger than the 256-wide
baseline, so the baseline must be retrained at the same width.
