#!/usr/bin/env bash
set -euo pipefail

# Run all 3 HALE-WAM training stages sequentially:
#   1. Pretrain (loads base VLM from HF, trains LoRA, saves base weights + lora/ adapters)
#   2. Midtrain (loads pretrain base ckpt, merges pretrain lora/, trains new LoRA, saves base + lora/)
#   3. Posttrain PPO/GRPO (loads midtrain base ckpt, merges midtrain lora/, trains RL + saves base + lora/)
#
# Optional env overrides:
#   TIER=nimbus               (nimbus | nimbus_qwen35_0_8B | base | nano | pico | ...)
#   POSTTRAIN_ALGO=ppo        (ppo | grpo)
#   LLM_DTYPE=bfloat16
#   MUJOCO_GL=egl             (egl | osmesa | glfw)
#   SKIP_PRETRAIN=0
#   SKIP_MIDTRAIN=0
#   SKIP_POSTTRAIN=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"

TIER="${TIER:-nimbus}"
POSTTRAIN_ALGO="${POSTTRAIN_ALGO:-ppo}"
LLM_DTYPE="${LLM_DTYPE:-bfloat16}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-0}"
SKIP_MIDTRAIN="${SKIP_MIDTRAIN:-0}"
SKIP_POSTTRAIN="${SKIP_POSTTRAIN:-0}"

PRETRAIN_CFG="configs/${TIER}/pretrain_mix.yaml"
MIDTRAIN_CFG="configs/${TIER}/midtrain.yaml"
POSTTRAIN_CFG="configs/${TIER}/${POSTTRAIN_ALGO}.yaml"
PRETRAIN_CKPT="outputs/experiments/${TIER}_pretrain/navik_vla_best.pt"

if [[ "${SKIP_PRETRAIN}" != "1" ]]; then
  echo "=== Stage 1/3: Pretrain (${PRETRAIN_CFG}) ==="
  uv run --no-sync hale-wam-train --config "${PRETRAIN_CFG}" --llm_dtype "${LLM_DTYPE}"
fi

if [[ "${SKIP_MIDTRAIN}" != "1" ]]; then
  echo "=== Stage 2/3: Midtrain (${MIDTRAIN_CFG}) ==="
  INIT_ARGS=()
  if [[ -f "${PRETRAIN_CKPT}" ]]; then
    INIT_ARGS=(--init_from "${PRETRAIN_CKPT}")
  fi
  uv run --no-sync hale-wam-train --config "${MIDTRAIN_CFG}" --llm_dtype "${LLM_DTYPE}" "${INIT_ARGS[@]}"
fi

if [[ "${SKIP_POSTTRAIN}" != "1" ]]; then
  echo "=== Stage 3/3: Posttrain ${POSTTRAIN_ALGO^^} (${POSTTRAIN_CFG}) ==="
  uv run --no-sync hale-wam-vlm-ppo all --config "${POSTTRAIN_CFG}"
fi

echo "=== All requested training stages finished ==="
