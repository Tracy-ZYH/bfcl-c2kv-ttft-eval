#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/zhuyuhan/project/bfcl-c2kv-ttft-eval}"
PY="${BFCL_PYTHON:-/home/zhuyuhan/miniconda3/envs/bfcl-c2kv-gpu/bin/python}"
PREP="${ROOT}/c2kv_eval/portable/ops/prepare_racer_six_backends.py"
RUNNER="${ROOT}/c2kv_eval/portable/ops/run_racer_universality_one_gpu.sh"
IDS="${ROOT}/artifacts/racer_six_backends/task_ids.smoke10.txt"
MODEL="${MODEL_PATH:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results/racer_six_backends_bfcl_long_smoke_gpu4567_$(date +%Y%m%d_%H%M%S)}"

[[ ! -e "${RESULT_ROOT}" ]] || { echo "Refusing to overwrite ${RESULT_ROOT}" >&2; exit 2; }
mkdir -p "${RESULT_ROOT}/drivers" "${RESULT_ROOT}/summary"
cd "${ROOT}"
"${PY}" "${PREP}" --allow-known-blockers

PIDS=()
cleanup() {
  set +e
  for pid in "${PIDS[@]:-}"; do kill -TERM "${pid}" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
}
trap cleanup INT TERM EXIT

port_is_free() {
  "${PY}" - "$1" <<'PYEND'
import socket, sys
sock = socket.socket()
try:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
finally:
    sock.close()
PYEND
}

wait_ready() {
  local pid="$1" port="$2" label="$3" deadline=$((SECONDS + 420))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "${label} exited during startup; see ${RESULT_ROOT}/drivers/${label}.log" >&2
      return 1
    fi
    (( SECONDS < deadline )) || {
      echo "${label} not ready; see ${RESULT_ROOT}/drivers/${label}.log" >&2
      return 1
    }
    sleep 2
  done
}

launch() {
  local gpu="$1" port="$2" proxy="$3" arms="$4" timeout="${5:-${UPSTREAM_TIMEOUT:-300}}"
  local label="gpu${gpu}"
  port_is_free "${port}" || { echo "port ${port} is already in use" >&2; exit 2; }
  env \
    GPU_ID="${gpu}" SERVER_PORT="${port}" PROXY_PORT_BASE="${proxy}" \
    CATEGORY=multi_turn_long_context CASES="${CASES:-10}" IDS_PATH="${IDS}" \
    MODEL_PATH="${MODEL}" TOKENIZER_PATH="${MODEL}" \
    RESULT_ROOT="${RESULT_ROOT}/${label}" ROOT="${ROOT}" BFCL_DIR="${ROOT}" \
    SGLANG_ROOT="${ROOT}/third_party" HISTORY_KV_TARGET_TOKENS= \
    UPSTREAM_TIMEOUT="${timeout}" \
    MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS:-2048}" \
    ARMS_SPEC="${arms}" \
    bash "${RUNNER}" >"${RESULT_ROOT}/drivers/${label}.log" 2>&1 &
  local pid=$!
  PIDS+=("${pid}")
  wait_ready "${pid}" "${port}" "${label}"
}

# Start model processes serially to avoid four simultaneous CPU/JIT load peaks.
launch 4 "${SERVER_PORT_4:-35440}" "${PROXY_PORT_4:-41400}" \
  "full streamingllm_r25 streamingllm_r25_racer"
launch 5 "${SERVER_PORT_5:-35450}" "${PROXY_PORT_5:-41500}" \
  "h2o_r25 h2o_r25_racer"
launch 6 "${SERVER_PORT_6:-35460}" "${PROXY_PORT_6:-41600}" \
  "snapkv_r25 snapkv_r25_racer c2kv c2kv_racer"
launch 7 "${SERVER_PORT_7:-35470}" "${PROXY_PORT_7:-41700}" \
  "pyramidkv_r25 pyramidkv_r25_racer commitkv" "${PYRAMID_UPSTREAM_TIMEOUT:-900}"

status=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || status=1
done
PIDS=()
trap - INT TERM EXIT

"${PY}" - "${RESULT_ROOT}" <<'PYEND'
import csv, json, sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("gpu*/summary/crossbackend_racer.json")):
    rows.extend(json.loads(path.read_text()))
expected = {
    "full",
    "streamingllm_r25", "streamingllm_r25_racer",
    "h2o_r25", "h2o_r25_racer",
    "snapkv_r25", "snapkv_r25_racer",
    "pyramidkv_r25", "pyramidkv_r25_racer",
    "c2kv", "c2kv_racer",
    "commitkv",
}
seen = {row.get("arm") for row in rows}
failures = []
if seen != expected:
    failures.append(f"arm set mismatch: missing={sorted(expected-seen)} extra={sorted(seen-expected)}")
for row in rows:
    errors = int(row.get("request_errors") or 0)
    detector_calls = int(row.get("detector_calls") or 0)
    if errors:
        failures.append(f"{row.get('arm')}: request_errors={errors}")
    if row.get("racer_enabled") and detector_calls == 0:
        failures.append(f"{row.get('arm')}: detector_calls=0")
fields = list(rows[0]) if rows else ["arm"]
out = root / "summary" / "crossbackend_racer.csv"
with out.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda row: str(row.get("arm"))))
(root / "summary" / "crossbackend_racer.json").write_text(
    json.dumps(sorted(rows, key=lambda row: str(row.get("arm"))), indent=2)
)
if failures:
    raise SystemExit("cross-backend validation failed: " + "; ".join(failures))
print(f"wrote {len(rows)} rows to {out}")
PYEND

if (( status != 0 )); then
  echo "one or more GPU workers failed; see ${RESULT_ROOT}/drivers" >&2
  exit "${status}"
fi
echo "completed; results: ${RESULT_ROOT}"
