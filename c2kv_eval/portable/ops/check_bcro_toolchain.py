"""Compile the failing SGLang TVM-FFI kernel without loading it or using a GPU."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def check():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU check requires CUDA_VISIBLE_DEVICES=''")
    if os.environ.get("TVM_FFI_CUDA_ARCH_LIST") != "12.0":
        raise ValueError("PRO 6000 compile check requires TVM_FFI_CUDA_ARCH_LIST=12.0")
    home = Path(os.environ["CUDA_HOME"]).resolve()
    nvcc = home / "bin/nvcc"
    for key in ("CUDACXX", "FLASHINFER_NVCC"):
        if Path(os.environ[key]).resolve() != nvcc.resolve():
            raise ValueError(f"{key} must use {nvcc}")
    if Path(shutil.which("nvcc") or "").resolve() != nvcc.resolve():
        raise ValueError("PATH selects a different nvcc")
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    match = re.search(r"release (\d+\.\d+)", version)
    if match is None:
        raise ValueError(f"Cannot parse CUDA version: {version}")

    import torch
    from tvm_ffi.cpp import build_inline
    from sglang.jit_kernel.utils import (
        DEFAULT_CFLAGS,
        DEFAULT_INCLUDE,
        KERNEL_PATH,
    )

    if torch.version.cuda != match.group(1):
        raise ValueError(f"Toolkit {match.group(1)} differs from torch CUDA {torch.version.cuda}")
    header = KERNEL_PATH / "csrc/elementwise/resolve_future_token_ids.cuh"
    # Use the actual scheduler kernel and FFI wrapper. build_inline only builds
    # the shared library; unlike load_inline it does not load or invoke it.
    source = (
        f'#include "{header}"\n'
        "TVM_FFI_DLL_EXPORT_TYPED_FUNC(resolve_future_token_ids, "
        "(ResolveFutureTokenIds<int64_t>::run));\n"
    )
    library = build_inline(
        name="bcro_resolve_future_token_ids_compile_check",
        cuda_sources=source,
        extra_cflags=DEFAULT_CFLAGS,
        extra_cuda_cflags=["-DSGL_CUDA_ARCH=1200", "-std=c++20", "-O3", "--expt-relaxed-constexpr"],
        extra_include_paths=DEFAULT_INCLUDE,
    )
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU check unexpectedly initialized CUDA")
    return {
        "status": "passed", "gpu_execution": False,
        "cuda_home": str(home), "nvcc": str(nvcc),
        "cuda_version": match.group(1), "torch": torch.__version__,
        "cc": os.environ["CC"], "cxx": os.environ["CXX"],
        "nvcc_ccbin": os.environ["NVCC_CCBIN"],
        "kernel": str(header), "compiled_library": str(library),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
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
