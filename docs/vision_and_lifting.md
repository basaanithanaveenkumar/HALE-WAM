# Vision Encoders, Sub-Variants, Spatial Lifting, LoRA Targets & Prompt Templates

This reference documents every vision backbone, spatial lifter, LLaMA-Factory-style `lora_target` option, prompt template, and checkpoint resume flow implemented in **HALE-WAM** (`Halo_VLA`) and **Halos-lift** (`lifting`).

---

## 1. Vision Encoders (`VISION_ENCODERS`)

All registered encoders live in [`src/Halo_VLA/models/vision_encoders/vision_encoder_registry.py`](../src/Halo_VLA/models/vision_encoders/vision_encoder_registry.py) and implement two contracts via `encode_features_and_spatial(encoder, images)`:

- **2-D sequence tokens:** `[B, N_2d, C]` for direct projection (`mlp`, `qformer`, `gated_cross_attention`) and optional `share_image_features`.
- **2-D spatial grid:** `[B, C, H_f, W_f]` consumed by `SpatialLifter` for 2-D → BEV/Tri-Plane lifting.

### Registered Encoders (13 registry keys across 3 families)

| Registry Key | Family / Wrapper | Default Backbone (`model_id` overridable) | Width `C` | Tokens at `224 px` | Default Trainable? | Key Sub-Variants & Internals |
|---|---|---|---|---|---|---|
| `vit`, `halo_vit` | Built-in `VisTransformer` | From-scratch ViT | `emb_dim` (`512`) | `196` (`14×14`, patch `16`) | **Yes** (`vision_freeze=False`) | Configurable `vit_num_layers`, `vit_num_heads`, `vit_mlp_dim`, `patch_size`. |
| `fastvit_t8` | `timm` (`TimmVisionEncoder`) | `fastvit_t8` | `384` | `49` (`7×7` map) | **Yes** (`3.17M` EdgeVLA scale) | RepMixer `3×3` depthwise conv stages 1–4; `features_only=True` spatial map `[B, 384, 7, 7]`. |
| `fastvit_sa12` | `timm` (`TimmVisionEncoder`) | `fastvit_sa12` | `512` | `49` (`7×7` map) | **Yes** (`10.41M`) | Stage 1–3 RepMixer conv + **Stage-4 multi-head self-attention (MHSA)**; also swap `model_id` for `fastvit_s12`, `fastvit_sa24`, `fastvit_ma36`. |
| `convnext_tiny` | `timm` (`TimmVisionEncoder`) | `convnext_tiny` | `768` | `49` (`7×7` map) | **Yes** (`27.82M`) | `7×7` depthwise conv + LayerNorm inverted bottleneck; swap `model_id` for `convnext_nano` / `convnext_small`. |
| `eva02_tiny` | `timm` (`TimmVisionEncoder`) | `eva02_tiny_patch14_224` | `192` | `256` (`16×16`) | **Yes** (`5.50M`) | Masked-image-modeling ViT with 2-D RoPE + SwiGLU; swap `model_id` for `eva02_small_patch14_224`. |
| `timm` | `timm` (`TimmVisionEncoder`) | Any `--vision_model_id` | Measured | Measured | Configurable | Generic wildcard: any `timm` CNN/ViT supporting `features_only=True`. |
| `siglip` | Hugging Face (`HFVisionEncoder`) | `google/siglip-base-patch16-224` | `768` | `196` (`14×14`, no CLS) | Frozen (`92.9M`; projector trains) | Sigmoid contrastive loss + MAP attention pooling; swap `model_id` for `siglip-large-patch16-384` (auto bilinearly resized). |
| `siglip2` | Hugging Face (`HFVisionEncoder`) | `google/siglip2-base-patch16-224` | `768` | `196` (`14×14`) | Frozen (`92.9M`; projector trains) | Adds captioning/dense self-distillation & `interpolate_pos_encoding=True`. |
| `clip` | Hugging Face (`HFVisionEncoder`) | `openai/clip-vit-base-patch16` | `768` | `197` (`[CLS]` + `196` patches) | Frozen (`85.8M`; projector trains) | Drops leading `[CLS]` token automatically in `tokens_to_spatial_grid` when reshaping to `[B, C, 14, 14]`. |
| `dinov2_small` | Hugging Face (`HFVisionEncoder`) | `facebook/dinov2-small` | `384` | `257` (`[CLS]` + `16×16`) | Frozen (`22.06M`; projector trains) | Self-supervised dense geometric features with `interpolate_pos_encoding=True`. |
| `dinov2_base` | Hugging Face (`HFVisionEncoder`) | `facebook/dinov2-base` | `768` | `257` (`[CLS]` + `16×16`) | Frozen (from checkpoint) | Higher-capacity DINOv2 variant (`86M`). |
| `internvit_300m` | Hugging Face (`HFVisionEncoder`) | `OpenGVLab/InternViT-300M-448px-V2_5` | `1024` | `1025` (`448 px` native) | Frozen (`~300M`) | Bilinearly resizes `224 px` VLA inputs to `448 px` automatically; drops `[CLS]` for spatial lifting. |

> Note: When using `llm.choice: lfm3-omni-2b`, `Lfm3OmniDecoder` uses LFM3-Omni's native `vision_tower` (SigLIP2-NaFlex) instead of the modular `VISION_ENCODERS` registry unless pre-projector lifting is enabled.

### Normalization & Resolution Invariant

Dataloaders normalize images with ImageNet statistics (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). Both `HFVisionEncoder` and `TimmVisionEncoder` precompute `scale` and `shift` buffers to transform batches exactly to each checkpoint's own processor statistics:

```
pixel_out = img * (std_ds / std_hf) + (mean_ds - mean_hf) / std_hf
```

---

## 2. Spatial Lifting Techniques (`LIFTING_TECHNIQUES` / `Halos-lift`)

All 8 spatial lifters from `Halos-lift` (`~/Music/Halos-lift`) plus `"none"` are exposed via [`SpatialLifter`](../src/Halo_VLA/nn/lifting/spatial_lifter.py):

```mermaid
flowchart LR
  IMG["2-D Spatial Features (B, N_cam, C, Hf, Wf)"] --> IN["1x1 in_proj -> lift_channels"]
  IN --> LIFT["Active Lifter (Halos-lift LIFTERS)"]
  LIFT -->|output_triplanes=false| BEV["BEV Grid (B, C', X, Y) -> HeightCompressor"]
  LIFT -->|output_triplanes=true| TPV["Tri-Planes xy [X,Y], xz [X,Z], yz [Y,Z]"]
  BEV & TPV --> OUT["out_proj + LayerNorm -> Projectors -> LLM + DiT"]
```

| Choice | Class in `Halos-lift` | Uses `K[R\|t]`? | Core Mechanism |
|---|---|---|---|
| `none` | Passthrough | No | Skips `SpatialLifter`; feeds 2-D encoder patches straight to `image_projector`. |
| `mlp_view` | `MLPViewLifter` | **No** | Geometry-free baseline (VPN style): per-camera linear mapping from `(H_f · W_f)` pixels to `(X · Y)` BEV cells + `ConvNormAct`. |
| `simple_bev` | `BilinearSamplingLifter` | Yes | Parameter-free projection of every 3-D voxel center `(x, y, z)` into every camera `(u, v)`, masked multi-camera average, `HeightCompressor`. |
| `depth_warp` | `DepthWarpLifter` | Yes | Predicts per-pixel categorical depth distribution (`DepthHead` softmax over `D` bins) × context (`C, D, H, W`), then **pulls** via trilinear `grid_sample`. |
| `lift_splat` | `LiftSplatLifter` | Yes | Lift-Splat-Shoot (LSS): unprojects frustum points `(B, N, D·H·W, 3)` and **scatters** outer-product `context ⊗ depth` via `voxel_pooling`. |
| `tiim` | `PolarRayLifter` | Yes | Translating Images into Maps (Saha et al., ICRA 2022): 1-D vertical column self-attention → radial depth-query cross-attention `(C, D, W)` → bilinear polar-to-Cartesian resample. |
| `bevformer` | `BEVFormerLifter` | Yes | Learned BEV grid queries (`X × Y`) refined across `num_layers` of spatial cross-attention (Z-pillar deformable sampling) + deformable self-attention. |
| `tpvformer` | `TPVFormerLifter` | Yes | Three orthogonal 2-D planes (`XY`, `XZ`, `YZ` = `X·Y + X·Z + Y·Z` tokens) executing **CVHA → per-plane ICA → FFN**. Supports `output_triplanes: true` + `share_image_features: true`. |
| `alpamayo` | `AlpamayoTriplaneLifter` | Yes | TPVFormer decoder with **MipNeRF-360 radial ray contraction** (`AlpamayoReferencePoints`) so spatial resolution focuses densely on the near manipulation workspace. |

---

## 3. LLaMA-Factory `lora_target` & Prompt Templates

### `model.llm.lora_target`

Configured in YAML (`configs/master/*.yaml`) or CLI (`--llm_lora_target`), resolved by [`resolve_lora_target_modules`](../src/Halo_VLA/models/lora_targets.py):

- `all` / `all-linear`: automatically discovers every `nn.Linear` leaf layer in the LLM (excluding `lm_head` & `embed_tokens`, which remain governed by `lora_train_embeddings`).
- `attention` / `attn`: expands to `["q_proj", "k_proj", "v_proj", "o_proj"]`.
- `mlp`: expands to `["gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"]`.
- `"q_proj,v_proj"` or `["q_proj", "v_proj"]`: explicit comma-separated string or list.
- `default` / `null`: falls back to the backbone's registered `LFM3_TARGETS` / family defaults.

### `data.template` / `--prompt_template`

Declarative prompt registry in [`src/Halo_VLA/prompts/`](../src/Halo_VLA/prompts/template_registry.py) shared across **all** dataloaders (`eo`, `hf_stream`, `egocentric`, `libero`, `simulation_bc`, `droid`, `moma`), interactive CLI, and `EpochVisualizer`:

- Choices: `auto`, `lfm3`, `chatml`, `qwen`, `default`, `llama3`, `gemma`, `mistral`, `alpaca`, `vicuna`, `plain`.
- `auto` infers the template directly from `model.llm.choice` (`lfm3-*` → `lfm3`, `qwen*` → `qwen`, `llama*` → `llama3`, `gemma*` → `gemma`, `mistral*`/`ministral*` → `mistral`).

---

## 4. Resume vs. Cross-Stage Warm Start

- **`train.resume` / `--resume path/to/halo_vla_epochN.pt`**: Exact intra-stage resume via [`CheckpointManager.resume`](../src/Halo_VLA/training/checkpoint_manager.py#L63-L102). Restores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `global_step`, and starts at `epoch + 1`. Guards `pos_encoding` and `flow_prediction` consistency. Checkpoints are saved atomically at the end of epochs when `save_every` optimizer steps have elapsed and on the final epoch.
- **`train.init_from` / `--init_from path/to/stage_ckpt.pt`**: Cross-stage warm-start via [`WarmStartLoader`](../src/Halo_VLA/utils/warm_start_loader.py) with fresh optimizer/scheduler (`epoch = 1`), transferring matching weights + slicing shared DiT modalities (e.g. `rgb` → `rgb + depth`) while cleanly skipping shape-mismatched adapters (e.g. `20`-D egocentric hands → `14`-D ALOHA).
