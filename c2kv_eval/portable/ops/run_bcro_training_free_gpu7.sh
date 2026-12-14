#!/usr/bin/env bash
set -u
set -o pipefail

# Diagnostic launcher only. It never hides a failed arm and keeps the tmux
# shell alive after cleanup so server/arm logs can be inspected.
ROOT="${ROOT:-/home/zhuyuhan/project/bfcl-c2kv-ttft-eval}"
PY="${BFCL_PYTHON:-/home/zhuyuhan/miniconda3/envs/bfcl-c2kv-gpu/bin/python}"
SGLANG_PYTHON="${SGLANG_PYTHON:-/home/zhuyuhan/miniconda3/envs/c2kv-sglang-gpu/bin/python}"
MODEL="${MODEL_PATH:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
ARTIFACT="${BCRO_ARTIFACT:-${ROOT}/artifacts/bcro/bcro_artifact.seed0.json}"
IDS="${IDS_PATH:-${ROOT}/artifacts/bcro/task_ids.120.txt}"
OUT="${RESULT_ROOT:-${ROOT}/results/bcro_training_free_gpu7_$(date +%Y%m%d_%H%M%S)}"
SERVER_PORT="${SERVER_PORT:-35740}"
PROXY_PORT_BASE="${PROXY_PORT_BASE:-40100}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
KEEP_SHELL="${KEEP_SHELL:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
ALLOW_KNOWN_BLOCKERS="${ALLOW_KNOWN_BLOCKERS:-0}"
CUDA_HOME_FOR_JIT="${CUDA_HOME_FOR_JIT:-/usr/local/cuda-13.0}"
CC_BIN="${CC_BIN:-/usr/bin/gcc-12}"
CXX_BIN="${CXX_BIN:-/usr/bin/g++-12}"

GPU_ID="${GPU_ID:-7}"
ARMS_CSV="${ARMS_CSV:-streamingllm_r25_racer,h2o_r25_racer}"
IFS=',' read -r -a ARMS <<< "$ARMS_CSV"

mkdir -p "$OUT/logs" "$OUT/runs"
exec > >(tee -a "$OUT/launcher.log") 2>&1
echo "result_root=$OUT"
echo "gpu=$GPU_ID"
echo "pid=$$"
echo "bfcl_python=$PY"
echo "sglang_python=$SGLANG_PYTHON"

SERVER_PID=""
cleanup() {
  local rc=$?
  set +e
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  printf '%s\n' "$rc" > "$OUT/launcher.exit_code"
  echo "launcher_exit=$rc"
  if [[ "$KEEP_SHELL" == 1 && -t 0 ]]; then
    echo "launcher finished; logs are under $OUT"
    read -r -p 'Press Enter to close this tmux shell, or inspect logs first: ' _
  fi
}
trap cleanup EXIT INT TERM

if [[ ! -f "$ARTIFACT" || ! -s "$IDS" ]]; then
  echo "missing artifact or task manifest" >&2
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "missing Python interpreter: $PY" >&2
  exit 2
fi
if [[ ! -x "$SGLANG_PYTHON" ]]; then
  echo "missing SGLang interpreter: $SGLANG_PYTHON" >&2
  exit 2
fi

RUN_IDS="$(paste -sd, "$IDS")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HISTORY_KV_TARGET_TOKENS=256
export PYTHONPATH="$ROOT:$ROOT/third_party:$ROOT/runtime:$ROOT/runtime/python:$ROOT/runtime/history_system${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

# Capabilities are checked before dependency/JIT checks or exposing a GPU.
echo "preflight"
if [[ "$ALLOW_KNOWN_BLOCKERS" != 0 ]]; then
  echo "ALLOW_KNOWN_BLOCKERS cannot bypass BCRO recovery checks in this launcher" >&2
  exit 2
fi
"$PY" -m c2kv_eval.portable.ops.prepare_racer_six_backends \
  --profile portable --arms "$ARMS_CSV" --output-dir "$OUT/preflight" \
  > "$OUT/preflight.json" 2> "$OUT/preflight.stderr.log"
preflight_rc=$?
cat "$OUT/preflight.json"
if [[ "$preflight_rc" -ne 0 ]]; then
  cat "$OUT/preflight.stderr.log" >&2
  echo "preflight failed; no server was started" >&2
  exit "$preflight_rc"
fi
"$PY" -c 'from c2kv_eval.portable import proxy, racer, bcro' \
  > "$OUT/client_import.log" 2>&1
import_rc=$?
if [[ "$import_rc" -ne 0 ]]; then
  cat "$OUT/client_import.log" >&2
  exit "$import_rc"
fi

# Pin both compiler and headers; /usr/bin/nvcc may resolve to an older toolkit.
export CUDA_HOME="$CUDA_HOME_FOR_JIT"
export CUDA_PATH="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export FLASHINFER_NVCC="$CUDACXX"
export CC="$CC_BIN" CXX="$CXX_BIN"
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
export PATH="$CUDA_HOME/nvvm/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1
# Isolate generated build files from previous toolchains and other runs.
export TVM_FFI_CACHE_DIR="$OUT/jit/tvm-ffi"
export FLASHINFER_WORKSPACE_BASE="$OUT/jit/flashinfer"
for compiler in "$CUDACXX" "$CC" "$CXX"; do
  if [[ ! -x "$compiler" ]]; then
    echo "missing compiler: $compiler; no server was started" >&2
    exit 2
  fi
done

# The client environment does not contain the SGLang serving dependencies.
"$SGLANG_PYTHON" - <<'PY'
import importlib.util
import sys

modules = (
    "orjson", "pybase64", "IPython", "fastapi", "uvloop", "uvicorn",
    "msgspec", "zmq", "torch", "sgl_kernel", "flashinfer", "triton",
)
missing = [name for name in modules if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"SGLang dependencies missing in {sys.executable}: {', '.join(missing)}")
print(f"server_dependency_check=ok python={sys.executable}")
PY
dependency_rc=$?
if [[ "$dependency_rc" -ne 0 ]]; then
  echo "server dependency check failed; no server was started" >&2
  exit "$dependency_rc"
fi

if ! CUDA_VISIBLE_DEVICES='' TVM_FFI_CUDA_ARCH_LIST=12.0 \
  "$SGLANG_PYTHON" "$ROOT/c2kv_eval/portable/ops/check_bcro_toolchain.py" \
  --report "$OUT/toolchain.json" > "$OUT/toolchain.log" 2>&1; then
  cat "$OUT/toolchain.log" >&2
  echo "CPU toolchain check failed; no server was started" >&2
  exit 1
fi
cat "$OUT/toolchain.json"
if [[ "$PREFLIGHT_ONLY" == 1 ]]; then
  echo "CPU preflight complete; no server was started"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
echo "starting server on physical GPU $GPU_ID, port $SERVER_PORT"
"$SGLANG_PYTHON" -m sglang.launch_server \
  --model-path "$MODEL" \
  --tokenizer-path "$MODEL" \
  --served-model-name c2kv-agent \
  --host 127.0.0.1 --port "$SERVER_PORT" \
  --dtype bfloat16 --random-seed 0 --skip-server-warmup \
  --tool-call-parser qwen25 --enable-return-hidden-states \
  --enable-c2kv --enable-streaming-session \
  --c2kv-gist-type dynamic-interleave --c2kv-gist-param qkv \
  --c2kv-query-proj base \
  --attention-backend triton \
  --decode-attention-backend triton \
  --prefill-attention-backend triton \
  --sampling-backend pytorch --disable-radix-cache \
  --page-size 1 --max-running-requests 1 \
  --context-length 262144 --max-total-tokens 262144 \
  --chunked-prefill-size 4096 \
  --disable-cuda-graph --disable-piecewise-cuda-graph \
  > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
echo "server_pid=$SERVER_PID"

deadline=$((SECONDS + STARTUP_TIMEOUT))
while ! curl --noproxy '*' -fsS "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "server exited; see $OUT/server.log" >&2
    tail -80 "$OUT/server.log" >&2 || true
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "server readiness timeout; see $OUT/server.log" >&2
    tail -80 "$OUT/server.log" >&2 || true
    exit 1
  fi
  sleep 2
done
echo "server_ready=true"

overall_rc=0
index=0
for arm in "${ARMS[@]}"; do
  out="$OUT/runs/$arm"
  proxy_port=$((PROXY_PORT_BASE + index))
  index=$((index + 1))
  echo "starting arm=$arm proxy_port=$proxy_port"
  "$PY" -m c2kv_eval.portable.run \
    --benchmark bfcl --categories multi_turn_long_context \
    --arm full --bcro-artifact "$ARTIFACT" --bcro-racer-arm "$arm" \
    --upstream "http://127.0.0.1:${SERVER_PORT}" --model c2kv-agent \
    --proxy-port "$proxy_port" --tokenizer "$MODEL" --bfcl-dir "$ROOT" \
    --run-ids "$RUN_IDS" --num-workers 1 --max-tasks 120 \
    --upstream-timeout 600 --max-completion-tokens 0 \
    --allow-unprofiled --doc-packing turn --max-doc-length 1024 \
    --max-doc-num 48 --out "$out" --exact-out \
    > "$OUT/logs/$arm.log" 2>&1
  arm_rc=$?
  printf '%s\t%s\n' "$arm" "$arm_rc" | tee -a "$OUT/arm_exit_codes.tsv"
  if [[ "$arm_rc" -ne 0 ]]; then
    overall_rc=1
    echo "arm failed; continuing to next arm: $arm" >&2
  fi
done

echo "diagnostic run complete; overall_rc=$overall_rc"
exit "$overall_rc"
