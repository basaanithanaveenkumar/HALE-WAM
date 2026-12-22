#!/usr/bin/env bash
set -uo pipefail

export MUJOCO_GL="${MUJOCO_GL:-egl}"
cd /home/ha/Music/test/HALE-WAM

echo "[$(date -Is)] Waiting for active patch_linear run to finish..."
while pgrep -f "ablation_mix_patch_linear.yaml" >/dev/null 2>&1; do
  sleep 15
done
echo "[$(date -Is)] patch_linear finished. Starting remaining Stage A arms."

for arm in conv_decoder dino_latent_decoder; do
  cfg="configs/nimbus/ablation_mix_${arm}.yaml"
  echo "========================================================================"
  echo "[$(date -Is)] Stage A arm: ${arm} (${cfg})"
  echo "========================================================================"
  uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
    || echo "WARNING: Stage A arm ${arm} exited non-zero"
done

echo "[$(date -Is)] Selecting Stage A winner and generating Stage B configs..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py stage_b

for arm in motion_weighted temporal_curriculum; do
  cfg="configs/nimbus/ablation_mix_${arm}.yaml"
  echo "========================================================================"
  echo "[$(date -Is)] Stage B arm: ${arm} (${cfg})"
  echo "========================================================================"
  uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
    || echo "WARNING: Stage B arm ${arm} exited non-zero"
done

echo "[$(date -Is)] Generating Stage C combined_best config..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py stage_c

cfg="configs/nimbus/ablation_mix_combined_best.yaml"
echo "========================================================================"
echo "[$(date -Is)] Stage C arm: combined_best (${cfg})"
echo "========================================================================"
uv run --no-sync hale-wam-train --config "${cfg}" --llm_dtype bfloat16 \
  || echo "WARNING: Stage C arm combined_best exited non-zero"

echo "[$(date -Is)] Generating quantitative summary and qualitative contact sheet..."
uv run --no-sync python scripts/nimbus_mix_ablation_helper.py summarize
echo "[$(date -Is)] >>> Nimbus pretrain_mix ablation sweep complete."
