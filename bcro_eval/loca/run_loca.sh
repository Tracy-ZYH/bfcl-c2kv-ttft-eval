#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOCA_ROOT="${LOCA_ROOT:-/home/zhuyuhan/project/benchmarks/LOCA-bench}"
METHOD="${METHOD:-all}"
LENGTH="${LENGTH:-all}"
TASK="${TASK:-}"
SMOKE_TASKS="${SMOKE_TASKS:-2}"
PHASE="${PHASE:-smoke}"
GPUS="${GPUS:-5}"
MODEL="${MODEL:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
ARTIFACT="${BCRO_ARTIFACT:-${ROOT}/artifacts/bcro/bcro_artifact.seed0.json}"
SGLANG_PYTHON="${SGLANG_PYTHON:-${HOME}/miniconda3/envs/c2kv-sglang-gpu/bin/python}"
LOCA_PYTHON="${LOCA_PYTHON:-${LOCA_ROOT}/.venv/bin/python}"
SGLANG_ROOT="${LOCA_SGLANG_ROOT:-${ROOT}/third_party/sglang}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results/bcro_crossdataset/loca/${PHASE}_$(date +%Y%m%d_%H%M%S)}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
TASK_TIMEOUT="${TASK_TIMEOUT:-900}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
MAX_TOOL_USES="${MAX_TOOL_USES:-}"
RUN_WALL_TIMEOUT="${RUN_WALL_TIMEOUT:-}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.65}"
C2KV_POOL_FRACTION="${C2KV_POOL_FRACTION:-0.15}"
PORT_OFFSET="${PORT_OFFSET:-0}"

[[ "${METHOD}" == "all" || "${METHOD}" == "full" || "${METHOD}" == "racer" || "${METHOD}" == "bcro" ]] || { echo "METHOD must be all, full, racer, or bcro" >&2; exit 2; }
[[ "${LENGTH}" == "all" || "${LENGTH}" == "8k" || "${LENGTH}" == "16k" || "${LENGTH}" == "32k" ]] || { echo "LENGTH must be all, 8k, 16k, or 32k" >&2; exit 2; }
[[ "${SMOKE_TASKS}" =~ ^[0-9]+$ && "${SMOKE_TASKS}" -ge 1 ]] || { echo "SMOKE_TASKS must be a positive integer" >&2; exit 2; }
cd "${ROOT}"
[[ "${PHASE}" == "smoke" || "${PHASE}" == "formal" ]] || {
  echo "PHASE must be smoke or formal" >&2; exit 2;
}
if [[ -z "${MAX_TOOL_USES}" ]]; then
  MAX_TOOL_USES=500
fi
if [[ -z "${RUN_WALL_TIMEOUT}" ]]; then
  if [[ "${PHASE}" == "smoke" ]]; then RUN_WALL_TIMEOUT=1800; else RUN_WALL_TIMEOUT=0; fi
fi
[[ "${RUN_WALL_TIMEOUT}" =~ ^[0-9]+$ ]] || {
  echo "RUN_WALL_TIMEOUT must be a non-negative integer" >&2; exit 2;
}
[[ "${PORT_OFFSET}" =~ ^[0-9]+$ ]] || {
  echo "PORT_OFFSET must be a non-negative integer" >&2; exit 2;
}
IFS=, read -r -a GPU_IDS <<<"${GPUS}"
if [[ "${#GPU_IDS[@]}" == 1 && -n "${GPU_IDS[0]}" ]]; then
  SINGLE_GPU=1
elif [[ "${#GPU_IDS[@]}" == 3 && -n "${GPU_IDS[0]}" && -n "${GPU_IDS[1]}" && -n "${GPU_IDS[2]}" ]]; then
  SINGLE_GPU=0
else
  echo "GPUS must contain one physical ID (serial), or three IDs (parallel)" >&2
  exit 2
fi
if [[ "${#GPU_IDS[@]}" == 3 && "${METHOD}" != "all" ]]; then echo "METHOD=${METHOD} requires a single GPU" >&2; exit 2; fi
for path in "${ROOT}" "${LOCA_ROOT}" "${MODEL}" "${TOKENIZER}" "${ARTIFACT}"; do
  [[ -e "${path}" ]] || { echo "missing required path: ${path}" >&2; exit 2; }
done
[[ -x "${SGLANG_PYTHON}" ]] || { echo "missing SGLang Python: ${SGLANG_PYTHON}" >&2; exit 2; }
"${SGLANG_PYTHON}" -m bcro_eval.loca.prepare_configs \
  --loca-root "${LOCA_ROOT}" --out-dir "${ROOT}/bcro_eval/loca/configs" \
  --smoke-tasks "${SMOKE_TASKS}" --task "${TASK}"
[[ -x "${LOCA_PYTHON}" ]] || {
  echo "missing LOCA environment: ${LOCA_PYTHON}; run bcro_eval/loca/setup_loca.sh" >&2; exit 2;
}
[[ ! -e "${RESULT_ROOT}" ]] || { echo "refusing to overwrite ${RESULT_ROOT}" >&2; exit 2; }
mkdir -p "${RESULT_ROOT}/servers" "${RESULT_ROOT}/summary"
: > "${RESULT_ROOT}/servers/child_processes.pids"

unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export PYTHONPATH="${ROOT}/bcro_eval/loca/compat:${ROOT}:$(dirname "${SGLANG_ROOT}"):${LOCA_ROOT}:${LOCA_ROOT}/mcp_convert:${PYTHONPATH:-}"

if [[ "${SINGLE_GPU}" == 1 ]]; then
  SERVER_PORTS=("$((38440 + PORT_OFFSET))")
  SERVER_GPUS=("${GPU_IDS[0]}")
  SERVER_NAMES=(shared)
else
  SERVER_PORTS=("$((38440 + PORT_OFFSET))" "$((38450 + PORT_OFFSET))" "$((38460 + PORT_OFFSET))")
  SERVER_GPUS=("${GPU_IDS[0]}" "${GPU_IDS[1]}" "${GPU_IDS[2]}")
  SERVER_NAMES=(full racer bcro)
fi
PIDS=()
LOCA_PID=""
cleanup() {
  set +e
  if [[ -n "${LOCA_PID:-}" ]]; then
    kill -TERM -- "-${LOCA_PID}" 2>/dev/null || kill -TERM "${LOCA_PID}" 2>/dev/null || true
  fi
  if [[ -f "${RESULT_ROOT}/servers/child_processes.pids" ]]; then
    while read -r child; do
      [[ -n "${child}" ]] || continue
      kill -TERM -- "-${child}" 2>/dev/null || kill -TERM "${child}" 2>/dev/null || true
    done < "${RESULT_ROOT}/servers/child_processes.pids"
  fi
  for pid in "${PIDS[@]:-}"; do kill -TERM -- "-${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true; done
  sleep 2
  if [[ -f "${RESULT_ROOT}/servers/child_processes.pids" ]]; then
    while read -r child; do
      [[ -n "${child}" ]] || continue
      kill -KILL -- "-${child}" 2>/dev/null || kill -KILL "${child}" 2>/dev/null || true
    done < "${RESULT_ROOT}/servers/child_processes.pids"
  fi
  if [[ -n "${LOCA_PID:-}" ]]; then
    kill -KILL -- "-${LOCA_PID}" 2>/dev/null || kill -KILL "${LOCA_PID}" 2>/dev/null || true
  fi
  for pid in "${PIDS[@]:-}"; do kill -KILL -- "-${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do wait "${pid}" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

start_server() {
  local name="$1" gpu="$2" port="$3"
  setsid env -u CUDA_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES="${gpu}" \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-13.0 \
    CUDACXX=/usr/local/cuda-13.0/bin/nvcc PATH="/usr/local/cuda-13.0/bin:${PATH}" \
    CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 NVCC_CCBIN=/usr/bin/g++-12 \
    CUDAHOSTCXX=/usr/bin/g++-12 MAX_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1 \
    PYTHONPATH="$(dirname "${SGLANG_ROOT}"):${PYTHONPATH}" \
    "${SGLANG_PYTHON}" -m sglang.launch_server \
    --model-path "${MODEL}" --tokenizer-path "${TOKENIZER}" \
    --served-model-name c2kv-agent --host 127.0.0.1 --port "${port}" \
    --dtype bfloat16 --random-seed 0 --tool-call-parser qwen25 \
    --enable-return-hidden-states --enable-c2kv --enable-streaming-session \
    --c2kv-gist-type dynamic-interleave --c2kv-gist-param qkv \
    --c2kv-query-proj base --c2kv-tools-dump full \
    --disable-radix-cache --page-size 1 --max-running-requests 1 \
    --attention-backend triton --decode-attention-backend triton \
    --prefill-attention-backend triton --sampling-backend pytorch \
    --disable-cuda-graph --disable-piecewise-cuda-graph \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --c2kv-pool-fraction "${C2KV_POOL_FRACTION}" \
    --context-length 262144 --max-total-tokens 262144 \
    --chunked-prefill-size 4096 --watchdog-timeout "$((TASK_TIMEOUT + 300))" \
    >"${RESULT_ROOT}/servers/${name}.log" 2>&1 &
  PIDS+=("$!")
}

for index in "${!SERVER_PORTS[@]}"; do
  start_server "${SERVER_NAMES[$index]}" "${SERVER_GPUS[$index]}" "${SERVER_PORTS[$index]}"
done
for index in "${!SERVER_PORTS[@]}"; do
  deadline=$((SECONDS + STARTUP_TIMEOUT))
  server_pid="${PIDS[$index]}"
  until curl --noproxy '*' -fsS "http://127.0.0.1:${SERVER_PORTS[$index]}/health" >/dev/null; do
    kill -0 "${server_pid}" 2>/dev/null || {
      echo "${SERVER_NAMES[$index]} server exited during startup; see ${RESULT_ROOT}/servers/${SERVER_NAMES[$index]}.log" >&2
      tail -n 80 "${RESULT_ROOT}/servers/${SERVER_NAMES[$index]}.log" >&2 || true
      exit 1
    }
    (( SECONDS < deadline )) || {
      echo "${SERVER_NAMES[$index]} server not ready; see ${RESULT_ROOT}/servers/${SERVER_NAMES[$index]}.log" >&2
      exit 1
    }
    sleep 2
  done
done

wait_ready() {
  local port="$1" pid="$2" log="$3" deadline=$((SECONDS + 120))
  until curl --noproxy '*' -fsS "http://127.0.0.1:${port}/health" >/dev/null; do
    kill -0 "${pid}" 2>/dev/null || { echo "process exited; see ${log}" >&2; return 1; }
    (( SECONDS < deadline )) || { echo "process not ready; see ${log}" >&2; return 1; }
    sleep 1
  done
}

start_proxy() {
  local arm="$1" upstream="$2" port="$3" request_log="$4" process_log="$5"
  setsid "${SGLANG_PYTHON}" -m bcro_eval.loca.portable_proxy \
    --upstream "${upstream}" --backend sglang --arm "${arm}" --port "${port}" \
    --request-log "${request_log}" --witness-tokenizer "${TOKENIZER}" \
    --query-projection base --doc-packing turn --max-doc-length 1024 \
    --max-doc-num 48 --max-history-sessions 1 --upstream-timeout "${TASK_TIMEOUT}" \
    --max-completion-tokens "${MAX_TOKENS}" >"${process_log}" 2>&1 &
  LAST_PID="$!"
  printf '%s\n' "${LAST_PID}" >> "${RESULT_ROOT}/servers/child_processes.pids"
}

run_loca() {
  local method="$1" length="$2" endpoint="$3" out="$4"
  local config loca_status
  local -a request_logs validation_flags
  if [[ "${PHASE}" == "smoke" ]]; then
    config="${ROOT}/bcro_eval/loca/configs/smoke_${length}.json"
  else
    config="${LOCA_ROOT}/task-configs/final_${length}_set_config.json"
  fi
  mkdir -p "${out}"
  setsid timeout --foreground --signal=TERM --kill-after=30 \
    "${RUN_WALL_TIMEOUT}" env PATH="$(dirname "${LOCA_PYTHON}"):${PATH}" \
    LOCA_LOCAL_HTTP_TIMEOUT="${TASK_TIMEOUT}" \
    LOCA_OPENAI_API_KEY=local-benchmark \
    LOCA_OPENAI_BASE_URL="${endpoint}/v1" \
    PYTHONPATH="${PYTHONPATH}" \
    "${LOCA_PYTHON}" -m loca.cli.main run -c "${config}" -s react \
    -o "${out}/loca" -m c2kv-agent --max-workers 1 --max-tool-uses "${MAX_TOOL_USES}" \
    --max-tokens "${MAX_TOKENS}" --timeout "${TASK_TIMEOUT}" --max-retries 1 \
    --max-context-size 262144 --no-context-reset --no-context-summary \
    --no-context-awareness --no-thinking-reset --no-reasoning-enabled \
    >"${out}/loca.log" 2>&1 &
  LOCA_PID="$!"
  set +e
  wait "${LOCA_PID}"
  loca_status="$?"
  set -e
  if [[ "${loca_status}" -ne 0 ]]; then
    echo "LOCA ${method}/${length} exited status ${loca_status}; see ${out}/loca.log" >&2
    return "${loca_status}"
  fi
  LOCA_PID=""
  if [[ "${method}" == "bcro" ]]; then
    request_logs=(
      --request-log "${out}/full_proxy.jsonl"
      --request-log "${out}/racer_proxy.jsonl"
    )
  else
    request_logs=(--request-log "${out}/proxy.jsonl")
  fi
  validation_flags=()
  if [[ "${PHASE}" == "smoke" ]]; then
    validation_flags+=(--require-tool-calls --require-completion-tool)
  fi
  "${SGLANG_PYTHON}" -m bcro_eval.loca.validate_run \
    --results "${out}/loca/results.json" \
    "${request_logs[@]}" "${validation_flags[@]}"
}

run_method() {
  local method="$1" server_port="$2" base_port="$3"
  local -a lengths=(8k 16k 32k)
  [[ "${LENGTH}" == "all" ]] || lengths=("${LENGTH}")
  for length in "${lengths[@]}"; do
    local out="${RESULT_ROOT}/${method}/${length}"
    mkdir -p "${out}"
    local children=() endpoint
    if [[ "${method}" == "full" ]]; then
      start_proxy full "http://127.0.0.1:${server_port}" "${base_port}" \
        "${out}/proxy.jsonl" "${out}/proxy.log"
      pid="${LAST_PID}"
      children+=("${pid}"); wait_ready "${base_port}" "${pid}" "${out}/proxy.log"
      endpoint="http://127.0.0.1:${base_port}"
    elif [[ "${method}" == "racer" ]]; then
      start_proxy c2kv_racer "http://127.0.0.1:${server_port}" "${base_port}" \
        "${out}/proxy.jsonl" "${out}/proxy.log"
      pid="${LAST_PID}"
      children+=("${pid}"); wait_ready "${base_port}" "${pid}" "${out}/proxy.log"
      endpoint="http://127.0.0.1:${base_port}"
    else
      full_port="${base_port}"; racer_port="$((base_port + 1))"; gateway_port="$((base_port + 2))"
      start_proxy full "http://127.0.0.1:${server_port}" "${full_port}" \
        "${out}/full_proxy.jsonl" "${out}/full_proxy.log"
      full_pid="${LAST_PID}"
      start_proxy c2kv_racer "http://127.0.0.1:${server_port}" "${racer_port}" \
        "${out}/racer_proxy.jsonl" "${out}/racer_proxy.log"
      racer_pid="${LAST_PID}"
      children+=("${full_pid}" "${racer_pid}")
      wait_ready "${full_port}" "${full_pid}" "${out}/full_proxy.log"
      wait_ready "${racer_port}" "${racer_pid}" "${out}/racer_proxy.log"
      setsid "${SGLANG_PYTHON}" -m bcro_eval.loca.gateway \
        --artifact "${ARTIFACT}" --tokenizer "${TOKENIZER}" \
        --full-upstream "http://127.0.0.1:${full_port}" \
        --racer-upstream "http://127.0.0.1:${racer_port}" \
        --port "${gateway_port}" --request-log "${out}/gateway.jsonl" \
        >"${out}/gateway.log" 2>&1 &
      gateway_pid="$!"; children+=("${gateway_pid}")
      printf '%s\n' "${gateway_pid}" >> "${RESULT_ROOT}/servers/child_processes.pids"
      wait_ready "${gateway_port}" "${gateway_pid}" "${out}/gateway.log"
      endpoint="http://127.0.0.1:${gateway_port}"
    fi
    run_loca "${method}" "${length}" "${endpoint}" "${out}"
    for child in "${children[@]}"; do kill -TERM -- "-${child}" 2>/dev/null || kill -TERM "${child}" 2>/dev/null || true; done
    for child in "${children[@]}"; do wait "${child}" 2>/dev/null || true; done
  done
}

if [[ "${SINGLE_GPU}" == 1 ]]; then
  echo "single-GPU serial run: physical GPU ${GPU_IDS[0]}"
  [[ "${METHOD}" == "all" || "${METHOD}" == "full" ]] && run_method full "${SERVER_PORTS[0]}" "$((39440 + PORT_OFFSET))"
  [[ "${METHOD}" == "all" || "${METHOD}" == "racer" ]] && run_method racer "${SERVER_PORTS[0]}" "$((39550 + PORT_OFFSET))"
  [[ "${METHOD}" == "all" || "${METHOD}" == "bcro" ]] && run_method bcro "${SERVER_PORTS[0]}" "$((39660 + PORT_OFFSET))"
else
  run_method full "${SERVER_PORTS[0]}" "$((39440 + PORT_OFFSET))" & WORKER_FULL=$!
  run_method racer "${SERVER_PORTS[1]}" "$((39550 + PORT_OFFSET))" & WORKER_RACER=$!
  run_method bcro "${SERVER_PORTS[2]}" "$((39660 + PORT_OFFSET))" & WORKER_BCRO=$!
  PIDS+=("${WORKER_FULL}" "${WORKER_RACER}" "${WORKER_BCRO}")
  status=0
  wait "${WORKER_FULL}" || status=1
  wait "${WORKER_RACER}" || status=1
  wait "${WORKER_BCRO}" || status=1
  [[ "${status}" == 0 ]] || { echo "one or more LOCA methods failed: ${RESULT_ROOT}" >&2; exit 1; }
fi
"${SGLANG_PYTHON}" -m bcro_eval.loca.summarize --root "${RESULT_ROOT}"
echo "completed; results: ${RESULT_ROOT}"
