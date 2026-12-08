#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${ROOT:-/home/zhuyuhan/project/bfcl-c2kv-ttft-eval-bcro-crossdataset}"
LOCA_ROOT="${LOCA_ROOT:-/home/zhuyuhan/project/benchmarks/LOCA-bench}"
LOCA_COMMIT="8b6fac49d9edd92922593e703b74ea255357c3ec"
CONDA="${CONDA:-/home/zhuyuhan/miniconda3/bin/conda}"
PREFIX="${LOCA_PREFIX:-${LOCA_ROOT}/.venv}"

if [[ ! -d "${LOCA_ROOT}/.git" ]]; then
  git clone https://github.com/hkust-nlp/LOCA-bench.git "${LOCA_ROOT}"
fi
cd "${ROOT}"
actual="$(git -C "${LOCA_ROOT}" rev-parse HEAD)"
[[ "${actual}" == "${LOCA_COMMIT}" ]] || {
  echo "LOCA checkout mismatch: expected ${LOCA_COMMIT}, got ${actual}" >&2
  echo "Use a clean checkout at the pinned commit; this script will not rewrite it." >&2
  exit 2
}
[[ -x "${CONDA}" ]] || { echo "missing conda: ${CONDA}" >&2; exit 2; }
if [[ ! -x "${PREFIX}/bin/python" ]]; then
  "${CONDA}" create -y -p "${PREFIX}" python=3.10 pip
fi
"${PREFIX}/bin/python" -m pip install --upgrade 'pip==25.3'
"${PREFIX}/bin/python" -m pip install -e "${LOCA_ROOT}"
"${PREFIX}/bin/python" -m pip install "fastmcp==2.11.2" "mcp==1.30.0"
PYTHONPATH="${ROOT}/bcro_eval/loca/compat:${ROOT}:${LOCA_ROOT}:${PYTHONPATH:-}" \
  "${PREFIX}/bin/python" -m bcro_eval.loca.verify_fastmcp_compat \
  --loca-root "${LOCA_ROOT}"
"${PREFIX}/bin/python" -m pip freeze --all > "${PREFIX}/requirements.freeze.txt"
"${PREFIX}/bin/python" -m bcro_eval.loca.prepare_configs \
  --loca-root "${LOCA_ROOT}" --out-dir "${ROOT}/bcro_eval/loca/configs" \
  --smoke-tasks 2
command -v node >/dev/null || {
  echo "Node.js is required by LOCA MCP tools; run the pinned checkout's install.sh." >&2
  exit 2
}
echo "LOCA environment ready: ${PREFIX}"
