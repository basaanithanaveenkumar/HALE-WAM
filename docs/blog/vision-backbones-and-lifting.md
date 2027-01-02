# Small SOTA vision encoders & 3-D spatial lifting

## Why

Large ViTs emit hundreds of 2-D patch tokens without metric 3-D structure. Edge VLAs benefit from compact encoders (like 4M-parameter FastViT-T8) and explicit 2-D to 3-D/BEV lifting.

## What

- **Vision registry (`src/Navik_VLA/models/vision_encoders/`):** Added `fastvit_t8`, `fastvit_sa12`, `convnext_tiny`, `eva02_tiny`, `dinov2_small`, `dinov2_base`, `siglip2`, and `internvit_300m`, all exposing `forward_spatial` `(B, C, H_f, W_f)` maps and paired with a fully trainable `image_projector`.
- **All 8 Halos-lift techniques (`src/Navik_VLA/nn/lifting/`):** `none`, `simple_bev`, `depth_warp`, `lift_splat`, `bevformer`, `tiim`, `tpvformer`, `mlp_view`, `alpamayo`.
- **TensorBoard diagnostics (`LiftingMetrics`):** Logs `lifting/pre_norm`, `lifting/post_norm`, `lifting/norm_ratio`, `lifting/post_std`, `lifting/effective_rank`, `lifting/token_cosine_sim`, `lifting/spatial_energy_entropy`, and `lifting/active_cell_fraction`.
