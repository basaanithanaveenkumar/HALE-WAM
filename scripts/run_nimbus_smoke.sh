#!/usr/bin/env bash
set -euo pipefail

# Turnkey HALE-WAM Nimbus single-episode / single-task smoke overfit runner:
#   Stage 1 (pretrain): 1 episode overfit + quadrant / rollout_model_view / rollout_task / attention_rollout + GPU table
#   Stage 2 (midtrain): 1 episode, 1 BC task (transfer) overfit + depth + consistency + all 4 GIFs + GPU table
#   Stage 3 (rl):       1 RL task (transfer) PPO/GRPO until task success + RL GIFs + stage progression film + GPU table
#
# Usage:
#   ./scripts/run_nimbus_smoke.sh [options]
#
# Options:
#   --tier NAME             Smoke tier: nimbus_smoke (default) or nimbus_qwen35_0_8B_smoke
#   --stage STAGE           Stage to run: all (default) | pretrain | midtrain | rl | verify
#   --pretrain-cfg NAME     Stage 1 config name: pretrain (default) or pretrain_mix
#   --algo NAME             Stage 3 algorithm: ppo (default) or grpo
#   --llm-dtype DTYPE       bfloat16 (default) | float16 | float32
#   --every-epoch-viz       Also render visualization GIFs after every training epoch
#   --no-require-rl-success Do not fail verification if RL after.success_rate == 0
#   -h, --help              Show this help message

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"

TIER="nimbus_smoke"
STAGE="all"
PRETRAIN_CFG_NAME="pretrain"
ALGO="ppo"
LLM_DTYPE="bfloat16"
EVERY_EPOCH_VIZ=0
REQUIRE_RL_SUCCESS="--require-rl-success"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      case "$2" in
        nimbus|nimbus_smoke) TIER="nimbus_smoke" ;;
        qwen35|nimbus_qwen35_0_8B|nimbus_qwen35_0_8B_smoke) TIER="nimbus_qwen35_0_8B_smoke" ;;
        *) TIER="$2" ;;
      esac
      shift 2
      ;;
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --pretrain-cfg)
      PRETRAIN_CFG_NAME="$2"
      shift 2
      ;;
    --algo)
      ALGO="$2"
      shift 2
      ;;
    --llm-dtype)
      LLM_DTYPE="$2"
      shift 2
      ;;
    --every-epoch-viz)
      EVERY_EPOCH_VIZ=1
      shift
      ;;
    --no-require-rl-success)
      REQUIRE_RL_SUCCESS="--no-require-rl-success"
      shift
      ;;
    -h|--help)
      sed -n '3,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

PRETRAIN_CFG="configs/${TIER}/${PRETRAIN_CFG_NAME}.yaml"
MIDTRAIN_CFG="configs/${TIER}/midtrain.yaml"
RL_CFG="configs/${TIER}/${ALGO}.yaml"

PRE_SUFFIX="pretrain"
if [[ "${PRETRAIN_CFG_NAME}" == "pretrain_mix" ]]; then
  PRE_SUFFIX="pretrain_mix"
fi
PRETRAIN_CKPT="outputs/experiments/${TIER}_${PRE_SUFFIX}/navik_vla_best.pt"

VIZ_EXTRA_ARGS=()
if [[ "${EVERY_EPOCH_VIZ}" == "1" ]]; then
  VIZ_EXTRA_ARGS=(--vis_every_epoch)
fi

echo "========================================================================"
echo "  HALE-WAM Nimbus Smoke Overfit Pipeline"
echo "  Tier: ${TIER} | Stage: ${STAGE} | Pretrain: ${PRETRAIN_CFG_NAME} | RL: ${ALGO}"
echo "  MUJOCO_GL=${MUJOCO_GL} | Precision dtype=${LLM_DTYPE}"
echo "========================================================================"

if [[ "${STAGE}" == "all" || "${STAGE}" == "pretrain" ]]; then
  echo ">>> [1/3] Stage 1 Pretrain Overfit (${PRETRAIN_CFG}) ..."
  uv run --no-sync hale-wam-train \
    --config "${PRETRAIN_CFG}" \
    --llm_dtype "${LLM_DTYPE}" \
    "${VIZ_EXTRA_ARGS[@]}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "midtrain" ]]; then
  echo ">>> [2/3] Stage 2 Midtrain Overfit (${MIDTRAIN_CFG}) ..."
  INIT_ARGS=()
  if [[ -f "${PRETRAIN_CKPT}" ]]; then
    INIT_ARGS=(--init_from "${PRETRAIN_CKPT}")
  fi
  uv run --no-sync hale-wam-train \
    --config "${MIDTRAIN_CFG}" \
    --llm_dtype "${LLM_DTYPE}" \
    "${INIT_ARGS[@]}" \
    "${VIZ_EXTRA_ARGS[@]}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "rl" ]]; then
  echo ">>> [3/3] Stage 3 RL Single-Task Success Run (${RL_CFG}) ..."
  uv run --no-sync hale-wam-vlm-ppo all --config "${RL_CFG}"
fi

echo ">>> Verifying smoke metrics, GPU gap telemetry, and visualization GIFs ..."
uv run --no-sync python -m Navik_VLA.evaluation.smoke_run_summary \
  --tier "${TIER}" \
  --pretrain-cfg "${PRETRAIN_CFG_NAME}" \
  --algo "${ALGO}" \
  --stage "${STAGE}" \
  "${REQUIRE_RL_SUCCESS}"
