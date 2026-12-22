#!/usr/bin/env bash
set -uo pipefail

export MUJOCO_GL="${MUJOCO_GL:-egl}"
cd /home/ha/Music/test/HALE-WAM

CFG_PREFIX="ablation_mix_full"
EXP_PREFIX="nimbus_mix_full"

for arm in patch_linear conv_decoder dino_latent_decoder; do
  cfg="configs/nimbus/${CFG_PREFIX}_${arm}.yaml"
  echo "========================================================================"
  echo "[$(date -Is)] Stage A (full epoch) arm: ${arm} (${cfg})"
  echo "========================================================================"
  uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
    || echo "WARNING: Stage A arm ${arm} exited non-zero"
done

echo "[$(date -Is)] Selecting Stage A winner and generating Stage B full-epoch configs..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py stage_b \
  --config-prefix "${CFG_PREFIX}" --exp-prefix "${EXP_PREFIX}"

for arm in motion_weighted temporal_curriculum; do
  cfg="configs/nimbus/${CFG_PREFIX}_${arm}.yaml"
  echo "========================================================================"
  echo "[$(date -Is)] Stage B (full epoch) arm: ${arm} (${cfg})"
  echo "========================================================================"
  uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
    || echo "WARNING: Stage B arm ${arm} exited non-zero"
done

echo "[$(date -Is)] Generating Stage C full-epoch combined_best config..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py stage_c \
  --config-prefix "${CFG_PREFIX}" --exp-prefix "${EXP_PREFIX}"

cfg="configs/nimbus/${CFG_PREFIX}_combined_best.yaml"
echo "========================================================================"
echo "[$(date -Is)] Stage C (full epoch) arm: combined_best (${cfg})"
echo "========================================================================"
uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
  || echo "WARNING: Stage C arm combined_best exited non-zero"

echo "[$(date -Is)] Generating full-epoch quantitative summary and qualitative contact sheet..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py summarize \
  --config-prefix "${CFG_PREFIX}" --exp-prefix "${EXP_PREFIX}"
echo "[$(date -Is)] >>> Nimbus pretrain_mix FULL-EPOCH ablation sweep complete."
