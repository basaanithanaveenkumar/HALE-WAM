# Lifting 2D vision features into 3D / bird's-eye view

A camera image is flat. A robot acts in a volume: the bar is *25 cm above the table*, the cup is
*behind* the gripper. This page describes the optional **spatial lifting** stage that turns each
camera's 2D feature map into a metric bird's-eye-view (BEV) grid before the language stack sees it.
It is off by default (`lifting_type: none`), so existing runs are unchanged.

## Why lift at all

The flow-matching action head reads tokens at `<halo_action>`; those tokens come from the vision
encoder. A 2D patch grid tells the model *what is where in the picture*, but not *how far away* it
is. Two frames of the same scene from different heights have different pixel layouts but the same
3D layout; lifting gives both frames a shared metric grid, which is what makes left/right and
near/far consistent across cameras and timesteps.

## The pieces

```mermaid
flowchart LR
  IMG["RGB (B, 3, H, W)"] --> ENC["vision encoder<br/>fastvit / siglip / vit"]
  ENC --> FEAT["2D features (B, C, Hf, Wf)"]
  FEAT --> LIFT["SpatialLifter<br/>depth_warp / simple_bev / ..."]
  LIFT --> BEV["BEV tokens (B, X*Y, C')"]
  BEV --> PROJ["image projector<br/>(trainable)"]
  PROJ --> TRANS["decoder"]
  LIFT -.-> TB["TensorBoard<br/>lifting/*"]
```

* `src/Navik_VLA/nn/lifting/spatial_lifter.py` wraps any lifter from the local `Halos-lift`
  package (`pip install -e ../Halos-lift`) and normalises channels in and out (`in_proj` / `out_proj` / `LayerNorm`), so a lifter never has to know the VLA's width.
* `encode_spatial_features()` in `models/vision_encoders` returns `(B, C, Hf, Wf)` for every
  encoder: pretrained Hugging Face towers expose `forward_spatial()`, a timm backbone returns its
  `features_only` map, and the built-in ViT is reshaped from its patch tokens.
* The projector input width becomes the lifter's output width and the image token count becomes
  the BEV cell count (`X * Y`), both written onto the config before the decoder is built.

### Techniques

`lifting_type` accepts any lifter registered in Halos-lift:

| name | idea | notes |
|---|---|---|
| `simple_bev` | learned 2D -> BEV resampling | cheapest, good baseline, no depth bins |
| `mlp_view` | per-view MLP into the grid | keeps camera identity, ignores geometry |
| `depth_warp` | predict a depth distribution, splat features along rays | geometry-aware, one depth-bin tensor |
| `lift_splat` | depth + Gaussian-style splatting | softer, more compute |
| `bevformer` / `tpvformer` | deformable / tri-perspective attention | strongest, slowest |
| `tiim` | transformer image-to-map with depth bins | middle ground |
| `alpamayo` | attention lifter with camera embeddings | for multi-camera rigs |

The first `num_layers` / `num_heads` / `depth_bins` / `default_fov_deg` arguments are forwarded to
the lifter that uses them; unused ones are ignored.

## Configure it

```yaml
model:
  vision:
    choice: fastvit_t8           # any encoder with a 2D feature map
  projector:
    choice: mlp
  lifter:
    choice: tpvformer            # none | simple_bev | depth_warp | tpvformer | ...
    resolution: [12, 12, 4]      # X, Y, Z voxel grid; tri-planes = X*Y + X*Z + Y*Z tokens
    x_bounds: [0.1, 1.3]         # metres ahead of the robot
    y_bounds: [-0.6, 0.6]        # metres left / right
    z_bounds: [-0.3, 0.7]        # metres up / down, used by depth lifters
    lift_channels: 128
    num_layers: 2
    num_heads: 4
    depth_bins: 16
    default_fov_deg: 70.0
    output_triplanes: true
    share_image_features: true   # also project original 2D encoder tokens alongside the 3 tri-planes
```

The same block is available as CLI flags (`--lifting_type`, `--lifting_resolution`, ...) because
the fields live on `NavikVLMConfig`. Resolution is a tuple; pass it as `12,12,4` on the command line.

## TensorBoard metrics

Every forward writes `model.last_lifting_metrics`, which `NavikVLATrainingStep` adds to
`StepOutput.vis_sub`; `TrainingLogger` prefixes them with `loss/` unless the key already contains a
slash. You therefore get, every logged step:

| tag | meaning |
|---|---|
| `lifting/pre_norm` | mean feature norm entering the lifter |
| `lifting/post_norm` | mean norm after the lifter + `out_proj` |
| `lifting/norm_ratio` | `post_norm / pre_norm`; collapsing or exploding features show up here |
| `lifting/post_std` | spread of the lifted features |
| `lifting/effective_rank` | participation ratio of the lifted token covariance |
| `lifting/token_cosine_sim` | mean cosine between neighbouring BEV cells |
| `lifting/spatial_energy_entropy` | how evenly energy is spread over the grid |
| `lifting/active_cell_fraction` | share of cells above a small energy threshold |
| `lifting/proj_xy_norm`, `proj_xz_norm`, `proj_yz_norm` | mean projected token norm emitted by each tri-plane projector |
| `lifting/inter_plane_cosine_sim` | cosine similarity across projected `xy`/`xz`/`yz` planes (detects plane collapse) |
| `lifting/proj_2d_norm` | mean projected norm of raw 2-D patch tokens when `share_image_features: true` |

A healthy run keeps `norm_ratio` within roughly 0.5-2.0 and `active_cell_fraction` near 1. If the
lifter collapses (`norm_ratio` -> 0) the projector and the action head see a constant grid, and
the loss plateaus; check the depth bounds first.

## TPVFormer step-by-step (inside Halos-lift + NavikVLM)

Unlike dense voxel grids ($O(X \cdot Y \cdot Z)$) or height-collapsed BEV ($O(X \cdot Y)$ only),
TPVFormer decomposes 3-D space into three orthogonal planes: **top** `xy` ($X \times Y$), **side**
`xz` ($X \times Z$), and **front** `yz` ($Y \times Z$).

```mermaid
flowchart LR
    V["2-D Vision Encoder<br/>tokens [B, N_2d, C] + spatial [B, N_cam, C, H_f, W_f]"] --> P1["1x1 in_proj -> inner channels"]
    V -. "share_image_features: true" .-> RP["raw_image_projector + 2D type emb"]
    P1 --> L["num_layers x TPVFormerLayer:<br/>1. CVHA across xy, xz, yz<br/>2. Per-plane deformable ICA into 2-D maps<br/>3. Post-norm FFN"]
    L --> SP["TPVPlanes.from_tokens + out_proj + LayerNorm"]
    SP --> TP["3 Trainable Plane Projectors (xy, xz, yz)<br/>+ learned plane_type_embeddings"]
    TP & RP --> LLM["Concat [xy, xz, yz (, 2D)] -> LLM & DiT context"]
```

1. **2-D extraction + `in_proj`**: `encode_features_and_spatial` runs the vision tower once to yield both raw 2-D tokens and spatial maps, then `SpatialLifter.in_proj` maps `C` into `inner` (a multiple of `num_heads` near `lift_channels`).
2. **Queries & 3-D reference points (`TPVReferencePoints`)**: initializes `X*Y + X*Z + Y*Z` learned plane queries (`240` tokens at `[12, 12, 4]`), `hybrid_reference_points` (`[B, Q, 3, 2]` across all three planes), and `camera_reference_points` (`(4, 8, 8)` normal-axis anchors projected into 2-D normalized `(u, v)` + visibility masks).
3. **Layer stack (`CVHA -> ICA -> FFN`)**: inside `TPVFormerLayer` in `Halos-lift`, **Cross-View Hybrid Attention (CVHA)** runs *first* so orthogonal planes exchange 3-D structure around `hybrid_reference_points`; **Image Cross-Attention (ICA)** runs *second* per split plane (`xy`, `xz`, `yz`) with deformable offsets around projected 3-D anchors; then post-norm `FFN` finishes each layer.
4. **Tri-plane extraction (`output_triplanes: true`)**: calls `TPVFormerLifter.lift_planes` directly—skipping voxel broadcast + `HeightCompressor`—and emits separate `xy`, `xz`, `yz` maps through `out_proj` + `LayerNorm`.
5. **Per-plane projectors & optional raw 2-D sharing (`share_image_features`)**: `NavikVLM` projects each plane through `triplane_projectors["xy"|"xz"|"yz"]` + learned `plane_type_embeddings`. Setting `share_image_features: true` also projects the original 2-D patch tokens through `raw_image_projector` + `raw_image_type_embedding` and appends them after `[xy, xz, yz]`.

## Measured smoke checks

Run on CPU with the repo's `.venv` (`PYTHONPATH=src`):

```
64 px tiny checks:
  vit + simple_bev               36 BEV tokens, projector width 64, 12 ms/frame
  fastvit_t8 + depth_warp        36 BEV tokens, 3.17M encoder params, forward ok
  LFM3-Omni-2B, lifting 0        4 tokens/image at 64 px (49 at 224 px)
  LFM3-Omni-2B, lifting 1        9 tokens/image at 64 px (144 at 224 px)

224 px FastViT-T8 + TPVFormer (12x12x4, latent_dim=512, 2 layers, Apple M4 CPU):
  no lifter                      49 tokens/frame | lifter 0      | proj 214,656  | 46.9 ms/fwd
  tpvformer (BEV collapse)      144 tokens/frame | lifter 1.33M  | proj 214,656  | 56.4 ms/fwd
  tpvformer (3 tri-planes)      240 tokens/frame | lifter 1.33M  | proj 643,968  | 64.9 ms/fwd
  tpvformer + 2D share          289 tokens/frame | lifter 1.33M  | proj + 214,656| 75.0 ms/fwd
```

`lifting/*` metrics on an untrained `simple_bev` forward: `pre_norm 8.0`, `post_norm 0.95`,
`norm_ratio 0.12`, `effective_rank 8.7`, `token_cosine_sim 0.95`. Those are *random-init* numbers,
not evidence that the lift helps; the point is that the signal is finite and logged.

## Omni backbones

`LiquidAI/LFM3-Omni-2B` has its own `vision_tower -> multi_modal_projector` path. Lifting is
disabled there by default so the checkpoint keeps its native pipeline. Setting
`model.llm.omni_allow_lifting_before_projector: true` inserts the lifter between the tower and the
projector: the merged patch tokens are un-merged to `(B, C, H, W)`, lifted into the BEV grid,
re-grouped into the projector's `downsample_factor x downsample_factor` blocks and projected. See
[`omni_backbone.md`](omni_backbone.md).

## Limits

* The rig is a **canonical pinhole approximation** (70 deg field of view, 15 deg pitch, yaw spread
  across cameras). Real intrinsics/extrinsics are not read from the dataset yet, so the metric
  scale is a prior, not a calibration. Add `cameras.intrinsics` / `extrinsics` to the config before
  claiming metric accuracy.
* The lifter assumes the robot base is at the origin of the grid; per-dataset extrinsics are not
  applied yet.
* No end-to-end accuracy result is claimed. The lifting stage is implemented, wired to TensorBoard,
  and smoke-tested; whether it improves a task is the next experiment.
