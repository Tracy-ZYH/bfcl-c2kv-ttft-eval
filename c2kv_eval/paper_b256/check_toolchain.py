"""CPU-only FlashInfer JIT compiler check for the PRO 6000 paper runner."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("This compile-only check requires CUDA_VISIBLE_DEVICES=''")
    if os.environ.get("FLASHINFER_CUDA_ARCH_LIST") != "12.0":
        raise ValueError("Set FLASHINFER_CUDA_ARCH_LIST=12.0 for the PRO 6000 check")
    home = Path(os.environ["CUDA_HOME"]).resolve()
    nvcc = home / "bin/nvcc"
    for key in ("CUDACXX", "FLASHINFER_NVCC"):
        if Path(os.environ[key]).resolve() != nvcc.resolve():
            raise ValueError(f"{key} must use {nvcc}")
    version_text = subprocess.check_output([str(nvcc), "--version"], text=True)
    match = re.search(r"release (\d+)\.(\d+)", version_text)
    if not match:
        raise ValueError(f"Cannot parse nvcc version: {version_text}")
    version = tuple(map(int, match.groups()))
    if version < (12, 9):
        raise ValueError("Installed FlashInfer requires CUDA >=12.9 for SM120; use CUDA13")

    import torch
    import flashinfer
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec
    from flashinfer.jit.cpp_ext import get_cuda_path

    if Path(get_cuda_path()).resolve() != home:
        raise ValueError("FlashInfer include path differs from compiler toolkit")
    torch_cuda = tuple(map(int, torch.version.cuda.split(".")[:2]))
    if torch_cuda != version:
        raise ValueError(f"Toolkit {version} differs from torch CUDA {torch_cuda}")
    workspace = jit_env.FLASHINFER_WORKSPACE_DIR
    checked = 0
    # FlashInfer retains build.ninja after CUDA_HOME changes.
    for ninja in workspace.rglob("build.ninja"):
        contents = ninja.read_text()
        for name, expected in (("cuda_home", str(home)), ("nvcc", str(nvcc))):
            entry = re.search(rf"^{name}\s*=\s*(.+)$", contents, re.MULTILINE)
            if entry is None:
                raise ValueError(f"Missing {name} in {ninja}")
            value = entry.group(1).strip().replace("$cuda_home", str(home))
            if Path(value).resolve() != Path(expected).resolve():
                raise ValueError(f"Stale {name}={value} in {ninja}; use a new FLASHINFER_WORKSPACE_BASE")
        if "/usr/include/cccl" in contents:
            raise ValueError(f"Mixed system CUDA headers in {ninja}; use a new JIT workspace")
        checked += 1

    # Compile/link a template launch to exercise the failing __cudaLaunch stub.
    # Never load this library or launch its kernel.
    with tempfile.TemporaryDirectory(prefix="paper-b256-toolchain-") as temp:
        source = Path(temp) / "probe.cu"
        source.write_text(
            "#include <cuda_runtime.h>\n"
            f'static_assert(CUDART_VERSION / 1000 == {version[0]}, "CUDA header mismatch");\n'
            f'static_assert((CUDART_VERSION % 1000) / 10 == {version[1]}, "CUDA minor mismatch");\n'
            "template<typename T> __global__ void probe_kernel(T* out) { out[0] = T(1); }\n"
            'extern "C" void compile_probe(float* out, cudaStream_t stream) {\n'
            "  probe_kernel<float><<<1, 1, 0, stream>>>(out);\n}\n"
        )
        spec = gen_jit_spec("paper_b256_toolchain_probe", [source])
        spec.write_ninja()
        commands = spec.get_compile_commands()
        if any(not cmd["command"].startswith(str(nvcc) + " ") for cmd in commands):
            raise ValueError("FlashInfer generated an unexpected compiler command")
        spec.build(verbose=True)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU preflight unexpectedly initialized CUDA")
        return {
            "status": "passed", "gpu_execution": False,
            "cuda_home": str(home), "nvcc": str(nvcc), "cuda_version": list(version),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "flashinfer": flashinfer.__version__, "workspace": str(workspace),
            "cached_ninja_files_checked": checked, "compile_commands": commands,
            "probe_library": str(spec.get_library_path()),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = check()
    except Exception as exc:
        args.report.write_text(json.dumps({"status": "failed", "error": str(exc)}, indent=2) + "\n")
        raise
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
