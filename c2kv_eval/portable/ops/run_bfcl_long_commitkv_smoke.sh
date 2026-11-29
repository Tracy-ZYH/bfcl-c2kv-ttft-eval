#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/zhuyuhan/project/bfcl-c2kv-ttft-eval-commitkv-recovery}"
GPU_ID="${GPU_ID:-0}"
MODEL_PATH="${MODEL_PATH:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
IDS_PATH="${IDS_PATH:-${ROOT}/artifacts/commitkv/task_ids.smoke2.txt}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results/commitkv_only_bfcl_long_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)}"

[[ -s "${IDS_PATH}" ]] || { echo "missing fixed IDs: ${IDS_PATH}" >&2; exit 2; }
[[ ! -e "${RESULT_ROOT}" ]] || { echo "refusing to overwrite ${RESULT_ROOT}" >&2; exit 2; }

cd "${ROOT}"
exec env \
  GPU_ID="${GPU_ID}" \
  SERVER_PORT="${SERVER_PORT:-35860}" \
  PROXY_PORT_BASE="${PROXY_PORT_BASE:-41860}" \
  CATEGORY=multi_turn_long_context \
  CASES="${CASES:-2}" \
  IDS_PATH="${IDS_PATH}" \
  MODEL_PATH="${MODEL_PATH}" \
  TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}" \
  RESULT_ROOT="${RESULT_ROOT}" \
  ROOT="${ROOT}" \
  BFCL_DIR="${ROOT}" \
  SGLANG_ROOT="${ROOT}/third_party" \
  ALLOW_UNPROFILED=1 \
  MAX_DOC_LENGTH=1024 \
  MAX_DOC_NUM=48 \
  ARMS_SPEC="commitkv" \
  bash "${ROOT}/c2kv_eval/portable/ops/run_racer_universality_one_gpu.sh"
