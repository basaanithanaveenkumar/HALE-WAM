# Depth and normal world-model targets

The world model can predict the future **geometry** of the scene as well as its pixels. With
`world_model.geometry: true`, one DiT denoises seven channels together: RGB (3), log-depth (1) and
surface normals (3). RGB is the auxiliary target: its flow error carries the smallest weight, and
the depth and normal terms carry the extra losses. Depth and normals describe the layout and the
motion of objects without lighting and texture, so they are a more direct signal for dynamics.
With `geometry: false` (the default) nothing changes.

```mermaid
flowchart LR
    V[video frame 224 px] --> T[teacher: MoGe-2]
    T --> C[(geometry cache on disk)]
    C --> D[DROIDDataset: future_geometry, future_valid]
    V --> D
    D --> W[DiT, 7 channels, MeanFlow]
    W --> L1[flow loss, RGB weight 0.25]
    W --> L2[GeometryLoss on the clean estimate]
```

## Ground truth is generated when training starts

The teacher is not trained and never runs in the training loop. When `DROIDDataset` is built with a
`geometry_cache_dir`, every video that has no labels yet is labelled once (the labels are checked
against the video's modification time). Later runs, and the ablation's two arms, read the same files.

| Teacher | Licence | Runs on | Note |
|---|---|---|---|
| `moge2` (`Ruicheng/moge-2-vitl-normal`, 331M) | MIT | CUDA, Apple GPU, CPU | the default |
| MoGe-3 | MIT | CUDA only | needs Triton and flex-gemm; add it as another `GeometryTeacher` |

About 5 s per 224 px frame on an Apple GPU, so a 166-frame episode takes about 15 minutes, once.

Install on a machine without CUDA (MoGe's current release needs it; the v2 release does not):

```bash
uv pip install --no-deps scipy click \
  "git+https://github.com/microsoft/MoGe.git@07444410f1" \
  "utils3d @ git+https://github.com/EasternJournalist/utils3d.git"
```

## Losses

All are computed on the clean estimate `z_r + (1 - r) * u`, on samples with `r = t`, and only on
pixels the teacher trusts (`future_valid`).

| Term | Definition | Config |
|---|---|---|
| flow | MeanFlow error, per-channel weighted (RGB 0.25, depth and normal 1) | `rgb_flow_weight` |
| depth | L1 on log-depth, plus L1 on its spatial gradient (edges) | `depth_loss_weight` |
| normal | `1 - cos` to the teacher normal | `normal_loss_weight` |
| consistency | normals derived from the predicted depth agree with the predicted normals | `consistency_loss_weight` |

Depth is predicted as `(log(metres) - 0.5) / 0.6` so its range matches the RGB channels. The
consistency term assumes a pinhole camera with a focal length of 0.6 image widths (the teacher's own
estimates on DROID frames are 0.5 to 0.9); on teacher output the derived and the teacher normals
agree at 0.91 cosine, so it is a soft constraint.

## Use

```bash
hale-wam-train --config configs/droid_one_episode_geometry.yaml --seed 0
```

`predict_visual_future(...)` then returns `rgb`, `depth` (metres) and `normal` per frame.

## Limits

- DROID only; the EO and MoMa loaders do not carry labels yet.
- The frames are resized to a square, so the teacher sees the squashed image the model sees. Its
  metric scale is therefore approximate; relative depth and normals are what the loss relies on.
- Language dreaming stays RGB-only.
