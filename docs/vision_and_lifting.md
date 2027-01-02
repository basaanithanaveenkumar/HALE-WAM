# Vision Encoders, Sub-Variants, Spatial Lifting, LoRA Targets & Prompt Templates

This reference documents every vision backbone, spatial lifter, LLaMA-Factory-style `lora_target` option, prompt template, and checkpoint resume flow implemented in **HALE-WAM** (`Navik_VLA`) and **Halos-lift** (`lifting`).

---

## 1. Vision Encoders (`VISION_ENCODERS`)

All registered encoders live in [`src/Navik_VLA/models/vision_encoders/vision_encoder_registry.py`](../src/Navik_VLA/models/vision_encoders/vision_encoder_registry.py) and implement two contracts via `encode_features_and_spatial(encoder, images)`:

- **2-D sequence tokens:** `[B, N_2d, C]` for direct projection (`mlp`, `qformer`, `gated_cross_attention`) and optional `share_image_features`.
- **2-D spatial grid:** `[B, C, H_f, W_f]` consumed by `SpatialLifter` for 2-D → BEV/Tri-Plane lifting.

### Registered Encoders (25 Apache-2.0 / MIT registry keys across 4 families)

| Registry Key | Family / Wrapper | Default Backbone (`model_id` overridable) | Width `C` | Spatial Grid / Tokens | Params (measured) | Key Sub-Variants & Internals |
|---|---|---|---|---|---|---|
| `vit`, `navik_vit` | Built-in `VisTransformer` | From-scratch ViT | `emb_dim` (`512`) | `14×14` (`196`) | `10.0M` (Trainable) | Configurable `vit_num_layers`, `vit_num_heads`, `vit_mlp_dim`, `patch_size`. |
| `fastvit_t8` | `timm` (`TimmVisionEncoder`) | `fastvit_t8` | `384` | `7×7` (`49`) | `3.17M` (Trainable) | RepMixer `3×3` depthwise conv stages 1–4; `features_only=True`. |
| `fastvit_sa12` | `timm` (`TimmVisionEncoder`) | `fastvit_sa12` | `512` | `7×7` (`49`) | `10.41M` (Trainable) | Stage 1–3 RepMixer + Stage-4 MHSA (`fastvit_s12`, `fastvit_ma36` via `model_id`). |
| `convnext_tiny` | `timm` (`TimmVisionEncoder`) | `convnext_tiny` | `768` | `7×7` (`49`) | `27.82M` (Trainable) | `7×7` depthwise conv + LayerNorm inverted bottleneck (`convnext_nano` via `model_id`). |
| `eva02_tiny` | `timm` (`TimmVisionEncoder`) | `eva02_tiny_patch14_224` | `192` | `16×16` (`256`) | `5.50M` (Trainable) | Masked-image-modeling ViT with 2-D RoPE + SwiGLU. |
| `timm` | `timm` (`TimmVisionEncoder`) | Any `--vision_model_id` | Measured | Measured | Configurable | Generic wildcard: any Apache/MIT `timm` backbone supporting `features_only=True`. |
| `pe_core_tiny` | `timm` / Meta `PE-Core` (Apache-2.0) | `vit_pe_core_tiny_patch16_384` | `192` | `24×24` (`576` @ 384px) | `5.60M` | Auto-resized to `384 px` native grid; CLIP-style semantic PE distilled from G. |
| `pe_core_small` | `timm` / Meta `PE-Core` (Apache-2.0) | `vit_pe_core_small_patch16_384` | `384` | `24×24` (`576` @ 384px) | `21.81M` | Auto-resized to `384 px` native grid. |
| `pe_core_base` | `timm` / Meta `PE-Core` (Apache-2.0) | `vit_pe_core_base_patch16_224` | `768` | `14×14` (`196` @ 224px) | `85.80M` | Native `224 px` vision-language PE tower. |
| `pe_core_large` | `timm` / Meta `PE-Core` (Apache-2.0) | `vit_pe_core_large_patch14_336` | `1024` | `24×24` (`576` @ 336px) | `303.51M` | Auto-resized to `336 px` native grid; distilled from `PE-Core-G`. |
| `pe_core_gigantic` | `timm` / Meta `PE-Core` (Apache-2.0) | `vit_pe_core_gigantic_patch14_448` | `1536` | `32×32` (`1024` @ 448px) | `1,851.73M` | Teacher ViT-G tower (`448 px` native, auto-resized). |
| `pe_lang_large` | `timm` / Meta `PE-Lang` (Apache-2.0) | `vit_pe_lang_large_patch14_448` | `1024` | `32×32` (`1024` @ 448px) | `291.42M` | LLM-aligned Perception Encoder (`PLM-3B` vision tower; `-Tiling` on HF). |
| `pe_lang_gigantic` | `timm` / Meta `PE-Lang` (Apache-2.0) | `vit_pe_lang_gigantic_patch14_448` | `1536` | `32×32` (`1024` @ 448px) | `1,740.92M` | LLM-aligned ViT-G (`PLM-8B` vision tower; `-Tiling` on HF). |
| `pe_spatial_tiny` | `timm` / Meta `PE-Spatial` (Apache-2.0) | `vit_pe_spatial_tiny_patch16_512` | `192` | `32×32` (`1024` @ 512px) | `5.68M` | High-density spatial ViT (`512 px` native, auto-resized). |
| `pe_spatial_small` | `timm` / Meta `PE-Spatial` (Apache-2.0) | `vit_pe_spatial_small_patch16_512` | `384` | `32×32` (`1024` @ 512px) | `21.98M` | Compact dense spatial features for lifting & contact geometry. |
| `pe_spatial_base` | `timm` / Meta `PE-Spatial` (Apache-2.0) | `vit_pe_spatial_base_patch16_512` | `768` | `32×32` (`1024` @ 512px) | `86.43M` | Base dense localization ViT (`512 px` native). |
| `pe_spatial_large` | `timm` / Meta `PE-Spatial` (Apache-2.0) | `vit_pe_spatial_large_patch14_448` (**Master Default**) | `1024` | `32×32` (`1024` @ 448px) | `303.96M` | Distilled dense spatial ViT-L (`448 px` native, auto-resized from `224 px`). |
| `pe_spatial_gigantic` | `timm` / Meta `PE-Spatial` (Apache-2.0) | `vit_pe_spatial_gigantic_patch14_448` | `1536` | `32×32` (`1024` @ 448px) | `1,851.89M` | Teacher dense spatial ViT-G (`448 px` native). |
| `siglip` | Hugging Face (`HFVisionEncoder`) | `google/siglip-base-patch16-224` | `768` | `14×14` (`196`, no CLS) | `92.9M` (Frozen) | Sigmoid contrastive loss + MAP attention pooling. |
| `siglip2` | Hugging Face (`HFVisionEncoder`) | `google/siglip2-base-patch16-224` | `768` | `14×14` (`196`) | `92.9M` (Frozen) | Captioning/dense self-distillation + `interpolate_pos_encoding=True`. |
| `clip` | Hugging Face (`HFVisionEncoder`) | `openai/clip-vit-base-patch16` | `768` | `14×14` (`197` w/ CLS) | `85.8M` (Frozen) | Drops leading `[CLS]` automatically in `tokens_to_spatial_grid`. |
| `dinov2_small` | Hugging Face (`HFVisionEncoder`) | `facebook/dinov2-small` | `384` | `16×16` (`257` w/ CLS) | `22.06M` (Frozen) | Apache-2.0 dense self-supervised ViT (`interpolate_pos_encoding=True`). |
| `dinov2_base` | Hugging Face (`HFVisionEncoder`) | `facebook/dinov2-base` | `768` | `16×16` (`257` w/ CLS) | `86M` (Frozen) | Higher-capacity Apache-2.0 DINOv2 ViT. |
| `internvit_300m` | Hugging Face (`HFVisionEncoder`) | `OpenGVLab/InternViT-300M-448px-V2_5` | `1024` | `32×32` (`1025` @ 448px) | `~300M` (Frozen) | MIT licensed (`OpenGVLab`); auto-resizes `224 px` VLA inputs to `448 px`. |

> **License policy note (`CLAUDE.md`):** Only MIT / Apache-2.0 backbones are registered in `VISION_ENCODERS`. Newer research checkpoints with custom/non-commercial/gated licenses—**NVIDIA `C-RADIOv3`/`v4`** (ViTs under NVIDIA Open Model License), **Meta `EUPE`** (`ViT-T/S/B` & `ConvNeXt-T/S/B` under FAIR Non-Commercial Research License), and **Meta `DINOv3`** (`ConvNeXt-T/S/B/L` & `ViT-S..7B` under gated DINOv3 License)—are excluded from default presets. When using `llm.choice: lfm3-omni-2b`, `Lfm3OmniDecoder` uses LFM3-Omni's native SigLIP2-NaFlex `vision_tower`.

### Normalization & Resolution Invariant

Dataloaders normalize images with ImageNet statistics (`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). Both `HFVisionEncoder` and `TimmVisionEncoder` precompute `scale` and `shift` buffers to transform batches exactly to each checkpoint's own processor statistics:

```
pixel_out = img * (std_ds / std_hf) + (mean_ds - mean_hf) / std_hf
```

---

## 2. Spatial Lifting Techniques (`LIFTING_TECHNIQUES` / `Halos-lift`)

All 8 spatial lifters from `Halos-lift` (`~/Music/Halos-lift`) plus `"none"` are exposed via [`SpatialLifter`](../src/Navik_VLA/nn/lifting/spatial_lifter.py):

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

Configured in YAML (`configs/master/*.yaml`) or CLI (`--llm_lora_target`), resolved by [`resolve_lora_target_modules`](../src/Navik_VLA/models/lora_targets.py):

- `all` / `all-linear`: automatically discovers every `nn.Linear` leaf layer in the LLM (excluding `lm_head` & `embed_tokens`, which remain governed by `lora_train_embeddings`).
- `attention` / `attn`: expands to `["q_proj", "k_proj", "v_proj", "o_proj"]`.
- `mlp`: expands to `["gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"]`.
- `"q_proj,v_proj"` or `["q_proj", "v_proj"]`: explicit comma-separated string or list.
- `default` / `null`: falls back to the backbone's registered `LFM3_TARGETS` / family defaults.

### `data.template` / `--prompt_template`

Declarative prompt registry in [`src/Navik_VLA/prompts/`](../src/Navik_VLA/prompts/template_registry.py) shared across **all** dataloaders (`eo`, `hf_stream`, `egocentric`, `libero`, `simulation_bc`, `droid`, `moma`), interactive CLI, and `EpochVisualizer`:

- Choices: `auto`, `lfm3`, `chatml`, `qwen`, `default`, `llama3`, `gemma`, `mistral`, `alpaca`, `vicuna`, `plain`.
- `auto` infers the template directly from `model.llm.choice` (`lfm3-*` → `lfm3`, `qwen*`/`sa2va*` → `qwen`, `minicpm5*`/`ouro*`/`slm4all*` → `chatml`, `llama*` → `llama3`, `gemma*` → `gemma`, `mistral*`/`ministral*` → `mistral`).

---

## 4. Curated LLM Backbones & Tier Sizing (`master` / `base` / `nano` / `pico` / `n_omni`)

Additional Apache-2.0 LLM families registered in [`src/Navik_VLA/models/llm_registry.py`](../src/Navik_VLA/models/llm_registry.py):

- **OpenBMB MiniCPM5 (`minicpm5-1b`, `minicpm5-2b`):** `openbmb/MiniCPM5-1B` (`1.08B`) and `openbmb/MiniCPM5-2B` (`2.52B`), dense GQA Llama-architecture backbones (`Apache-2.0`).
- **ByteDance Ouro LoopLMs (`ouro-1.4b`, `ouro-1.4b-thinking`, `ouro-2.6b`, `ouro-2.6b-thinking`):** recurrent-depth Looped Language Models (`24` layers × `4` UT steps, `Apache-2.0`, loaded via [`load_ouro_backbone`](../src/Navik_VLA/models/ouro_backbone.py) with `transformers` v5 `pad_token_id` + RoPE/mask compatibility).
- **ByteDance Sa2VA (`sa2va-1b`, `sa2va-4b`):** `ByteDance/Sa2VA-1B` / `Sa2VA-4B` (`Apache-2.0`); [`load_sa2va_text_backbone`](../src/Navik_VLA/models/sa2va_text_tower.py) extracts the Qwen2 text tower directly from `llm_config` + `language_model.*` safetensors.

Every tier folder (`pretrain.yaml`, `midtrain.yaml`, `finetune.yaml`) maintains `flow_matching_action_decoder ≈ 0.50 × meanflow_visual_predictor`:

| Tier Folder | Vision Encoder | LLM Backbone | MeanFlow DiT | Flow Action Decoder (`0.50×`) |
|---|---|---|---|---|
| `configs/master/` | `pe_spatial_large` (`303.96M`) | `slm4all-v1` (`135M`) | `1024w × 6d × 16h` (`121.8M`) | `576w × 8d × 9h` (`59.6M`, `0.489×`) |
| `configs/base/` | `pe_spatial_base` (`86.43M`) | `ouro-1.4b` → `ouro-1.4b-thinking` | `512w × 8d × 8h` (`43.1M`) | `480w × 4d × 8h` (`21.1M`, `0.490×`) |
| `configs/nano/` | `pe_spatial_base` (`86.43M`) | `minicpm5-1b` (`1.08B`) | `384w × 6d × 8h` (`20.5M`) | `384w × 3d × 8h` (`10.3M`, `0.502×`) |
| `configs/pico/` | `pe_spatial_base` (`86.43M`) | `qwen3.5-0.8b` (`0.75B`) | `512w × 8d × 8h` (`43.1M`) | `480w × 4d × 8h` (`21.1M`, `0.490×`) |
| `configs/n_omni/` | Native Omni (`none`) | `lfm3-omni-2b` (`2.00B`) | `512w × 8d × 8h` (`43.1M`) | `480w × 4d × 8h` (`21.1M`, `0.490×`) |

---

## 5. Resume vs. Cross-Stage Warm Start

- **`train.resume` / `--resume path/to/navik_vla_epochN.pt`**: Exact intra-stage resume via [`CheckpointManager.resume`](../src/Navik_VLA/training/checkpoint_manager.py#L63-L102). Restores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`, `global_step`, and starts at `epoch + 1`. Guards `pos_encoding` and `flow_prediction` consistency. Checkpoints are saved atomically at the end of epochs when `save_every` optimizer steps have elapsed and on the final epoch.
- **`train.init_from` / `--init_from path/to/stage_ckpt.pt`**: Cross-stage warm-start via [`WarmStartLoader`](../src/Navik_VLA/utils/warm_start_loader.py) with fresh optimizer/scheduler (`epoch = 1`), transferring matching weights + slicing shared DiT modalities (e.g. `rgb` → `rgb + depth`) while cleanly skipping shape-mismatched adapters (e.g. `20`-D egocentric hands → `14`-D ALOHA).
