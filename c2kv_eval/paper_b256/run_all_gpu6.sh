#!/usr/bin/env bash
# Run the frozen paper-b256 grid sequentially on physical GPU 6.
# A failed cell is recorded and does not stop the remaining cells.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH_PY="${BENCH_PY:-/home/zhuyuhan/lyc/kvswap/venv-client/bin/python}"
SERVER_PY="${SERVER_PY:-/home/zhuyuhan/miniconda3/envs/c2kv-sglang-gpu/bin/python}"
CHECKPOINT="${CHECKPOINT:-/home/zhuyuhan/models/b_history/arm-C/seed-42/checkpoint-1000}"
EMBEDDING="${EMBEDDING:-/home/zhuyuhan/lyc/models/Qwen3-Embedding-0.6B}"
PAPER_SOURCE="${PAPER_SOURCE:-${ROOT}/third_party/racer-paper}"
ENGINE="${ENGINE:-${ROOT}/sglang-paper}"
SERVER_PORT_BASE="${SERVER_PORT_BASE:-34600}"
PROXY_PORT_BASE="${PROXY_PORT_BASE:-34700}"
OUT="${OUT:-${ROOT}/results/paper_b256_gpu6_$(date +%Y%m%d_%H%M%S)}"

mkdir -p "${OUT}"

ensure_checkout() {
  local source="$1"
  local destination="$2"
  if [[ -d "${destination}/.git" ]]; then
    return 0
  fi
  if [[ -e "${destination}" ]]; then
    echo "ERROR: incomplete checkout path exists: ${destination}" >&2
    return 1
  fi
  echo "Cloning ${source} -> ${destination}"
  git clone "${source}" "${destination}"
}

if ! ensure_checkout "${ROOT}/third_party/racer-sources/racer-paper.bundle" "${PAPER_SOURCE}"; then
  exit 2
fi
if ! ensure_checkout "${ROOT}/third_party/racer-sources/sglang-paper.bundle" "${ENGINE}"; then
  exit 2
fi

if [[ ! -x "${BENCH_PY}" || ! -x "${SERVER_PY}" ]]; then
  echo "ERROR: benchmark or server Python is missing" >&2
  exit 2
fi
if [[ ! -f "${CHECKPOINT}/config.json" ]]; then
  echo "ERROR: checkpoint is missing: ${CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -f "${EMBEDDING}/config.json" ]]; then
  echo "ERROR: embedding model is missing: ${EMBEDDING}" >&2
  exit 2
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export CUDA_PATH="${CUDA_HOME}"
export CUDACXX="${CUDA_HOME}/bin/nvcc"
export FLASHINFER_NVCC="${CUDA_HOME}/bin/nvcc"
export CC="${CC:-/usr/bin/gcc-12}"
export CXX="${CXX:-/usr/bin/g++-12}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-12}"
export NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++-12}"
export PATH="${CUDA_HOME}/nvvm/bin:${CUDA_HOME}/bin:${PATH}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${HOME}/.cache/paper-b256-cuda13-toolchain-v2}"
cd "${ROOT}" || exit 2

# Compile/link only, without starting a CUDA context or service.
if ! CUDA_VISIBLE_DEVICES="" FLASHINFER_CUDA_ARCH_LIST="12.0" \
  "${SERVER_PY}" "${ROOT}/c2kv_eval/paper_b256/check_toolchain.py" \
    --report "${OUT}/toolchain.json" >"${OUT}/toolchain.log" 2>&1; then
  cat "${OUT}/toolchain.log" >&2
  echo "ERROR: CPU toolchain preflight failed; no server started: ${OUT}" >&2
  exit 2
fi
if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
  echo "CPU toolchain preflight passed: ${OUT}/toolchain.json"
  exit 0
fi
# Bind by NVML UUID: CUDA ordinal 6 can differ from nvidia-smi physical GPU 6.
GPU_UUID="$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)" || exit 2
if [[ ! "${GPU_UUID}" =~ ^GPU-[a-fA-F0-9-]+$ ]]; then
  echo "ERROR: cannot resolve physical GPU 6 UUID" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
nvidia-smi -i 6 --query-gpu=index,uuid,name,memory.used,memory.total \
  --format=csv >"${OUT}/gpu_identity.csv" || exit 2
echo "physical GPU 6: ${GPU_UUID}; results: ${OUT}"
BACKENDS=(commitkv streamingllm h2o snapkv pyramidkv c2kv)
failed=0
index=0

run_cell() {
  local split="$1"
  local mode="$2"
  local backend="${3:-}"
  local tag="${split}_${mode}"
  [[ -n "${backend}" ]] && tag+="_${backend}"
  local cell_out="${OUT}/${tag}"
  local log="${OUT}/${tag}.log"
  local server_port=$((SERVER_PORT_BASE + index * 2))
  local proxy_port=$((PROXY_PORT_BASE + index * 2))
  index=$((index + 1))

  echo "===== START ${tag} (server=${server_port}, proxy=${proxy_port}) ====="
  if [[ "${mode}" == "full" ]]; then
    "${BENCH_PY}" -m c2kv_eval.paper_b256.run run \
      --split "${split}" --mode full \
      --engine "${ENGINE}" --paper-source "${PAPER_SOURCE}" \
      --checkpoint "${CHECKPOINT}" --embedding-model "${EMBEDDING}" \
      --server-python "${SERVER_PY}" \
      --server-port "${server_port}" --proxy-port "${proxy_port}" \
      --out "${cell_out}" >"${log}" 2>&1
  else
    "${BENCH_PY}" -m c2kv_eval.paper_b256.run run \
      --split "${split}" --backend "${backend}" --mode "${mode}" \
      --engine "${ENGINE}" --paper-source "${PAPER_SOURCE}" \
      --checkpoint "${CHECKPOINT}" --embedding-model "${EMBEDDING}" \
      --server-python "${SERVER_PY}" \
      --server-port "${server_port}" --proxy-port "${proxy_port}" \
      --out "${cell_out}" >"${log}" 2>&1
  fi
  local status=$?
  if [[ ${status} -eq 0 ]]; then
    echo "===== DONE ${tag}: ${cell_out} ====="
  else
    failed=$((failed + 1))
    printf '%s\t%s\t%s\n' "${tag}" "${status}" "${log}" >>"${OUT}/failed_cells.tsv"
    echo "===== FAILED ${tag} status=${status}; continuing; log=${log} =====" >&2
  fi
}

for split in long_context base; do
  run_cell "${split}" full
  for backend in "${BACKENDS[@]}"; do
    run_cell "${split}" only "${backend}"
    run_cell "${split}" racer "${backend}"
  done
done

printf 'completed: %s\nfailed_cells=%s\n' "${OUT}" "${failed}"
if [[ -f "${OUT}/failed_cells.tsv" ]]; then
  echo "failure manifest: ${OUT}/failed_cells.tsv"
fi
if (( failed > 0 )); then
  exit 1
fi
exit 0
