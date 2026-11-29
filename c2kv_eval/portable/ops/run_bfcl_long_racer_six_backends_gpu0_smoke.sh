#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/zhuyuhan/project/bfcl-c2kv-ttft-eval}"
PY="${BFCL_PYTHON:-/home/zhuyuhan/miniconda3/envs/bfcl-c2kv-gpu/bin/python}"
PREP="${ROOT}/c2kv_eval/portable/ops/prepare_racer_six_backends.py"
IDS="${ROOT}/artifacts/racer_six_backends/task_ids.smoke10.txt"
MODEL="${MODEL_PATH:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results/racer_six_backends_bfcl_long_smoke_gpu0_$(date +%Y%m%d_%H%M%S)}"

cd "${ROOT}"
"${PY}" "${PREP}" --allow-known-blockers

# CommitKV/CommitKV+RACER are intentionally absent until their portable
# request bridge is implemented. The launcher must never substitute another
# selector under those paper labels.
exec env \
  GPU_ID=0 \
  SERVER_PORT="${SERVER_PORT:-34740}" \
  PROXY_PORT_BASE="${PROXY_PORT_BASE:-40100}" \
  UPSTREAM_TIMEOUT="${UPSTREAM_TIMEOUT:-300}" \
  MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-2048}" \
  CATEGORY=multi_turn_long_context \
  CASES=10 \
  IDS_PATH="${IDS}" \
  MODEL_PATH="${MODEL}" \
  TOKENIZER_PATH="${MODEL}" \
  RESULT_ROOT="${RESULT_ROOT}" \
  ROOT="${ROOT}" \
  BFCL_DIR="${ROOT}" \
  SGLANG_ROOT="${ROOT}/third_party" \
  HISTORY_KV_TARGET_TOKENS= \
  ARMS_SPEC="full streamingllm_r25 streamingllm_r25_racer h2o_r25 h2o_r25_racer snapkv_r25 snapkv_r25_racer pyramidkv_r25 pyramidkv_r25_racer c2kv c2kv_racer" \
  bash "${ROOT}/c2kv_eval/portable/ops/run_racer_universality_one_gpu.sh"
