#!/usr/bin/env bash
set -euo pipefail

# 3-arm 350-epoch Stage 1 pretrain ablation comparing world-model decoders:
#   1. patch_linear        (baseline linear 8x8 unpatchify)
#   2. conv_decoder        (3-stage Bilinear + 3x3 ConvPatchDecoder)
#   3. dino_latent_decoder (DINOv2 latent MeanFlow DiT + DinoLatentPixelDecoder)

export MUJOCO_GL="${MUJOCO_GL:-egl}"

for arm in patch_linear conv_decoder dino_latent_decoder; do
  cfg="configs/nimbus_smoke/ablation_${arm}.yaml"
  echo "========================================================================"
  echo "  Starting ablation arm: ${arm} (${cfg})"
  echo "========================================================================"
  uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16
done

echo ">>> All 3 ablation arms complete."
