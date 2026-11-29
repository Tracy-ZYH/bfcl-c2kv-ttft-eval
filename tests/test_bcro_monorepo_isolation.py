from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/bcro"

EXPECTED_SHA256 = {
    "bcro_artifact.seed0.json": "22f7f08ada9ed7588c85774aa2f4789e9a69e113279e502f22c73f0ca295a84d",
    "split.seed0.csv": "87d6f5ae491465e07f5cc09c4ebeed90e7376e317da35ae3964879a19f160c19",
    "bcrs_v2_artifact.json": "59bc33b46eee2a799cb88d1df3e6439d5128f99ed138b4337949fdc50c253891",
    "eval_policy_bfcl_long_fixed256.json": "4bd62b79a713c01d791b576a918762c73a42e3a77fa4f9dd4a24848ea4bf0246",
    "eval_capacity_bfcl_long.json": "ae8bba4161bea8ad8f90731381c3a1e6c033461b489d09a11ebd47d000ab4d66",
    "task_ids.120.txt": "405baee78cfa26cfe351c1483021e0d216e82b9d4ae8041ccefae706fcc29d74",
}

FORBIDDEN_SOURCE_ROOTS = (
    "/home/zhuyuhan/project/c2kv-retrieval-quality",
    "/home/zhuyuhan/project/kvoffload-sglang-c2kv-ttft",
    "/home/zhuyuhan/project/kvoffload-sglang-c2kv-pr5-runtime",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_bcro_artifact_hashes() -> None:
    present = {path.name for path in ARTIFACTS.iterdir() if path.name in EXPECTED_SHA256}
    assert present == set(EXPECTED_SHA256)
    for name, expected in EXPECTED_SHA256.items():
        assert _sha256(ARTIFACTS / name) == expected


def test_formal_entrypoints_do_not_reference_external_source_repos() -> None:
    paths = [
        ROOT / "runtime/history_system/run_c1.py",
        ROOT / "c2kv_eval/portable/ops/run_bfcl_long_bcro_stage_b_gpu0.sh",
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    for forbidden in FORBIDDEN_SOURCE_ROOTS:
        assert forbidden not in text


def test_bcro120_manifest_and_config() -> None:
    import json

    config = json.loads((ARTIFACTS / "bcro120_config.json").read_text(encoding="utf-8"))
    task_ids = [
        line.strip()
        for line in (ARTIFACTS / "task_ids.120.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert config["schema"] == "bcro-120-reproduction-config-v1"
    assert config["task_count"] == len(task_ids) == len(set(task_ids)) == 120
    assert _sha256(ARTIFACTS / "task_ids.120.txt") == config["task_manifest_sha256"]
    assert config["stage_a2_test_count"] == 117
    assert len(config["additional_task_ids"]) == 3
    assert set(config["additional_task_ids"]) <= set(task_ids)
    assert config["guards"]["readonly_repeat_previous_turn"] is False
    assert config["guards"]["shared_regeneration_budget"] == 1


def test_runtime_imports_with_monorepo_only_pythonpath(tmp_path: Path) -> None:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join(
            (str(ROOT), str(ROOT / "runtime/history_system"))
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "BCRO_MONOREPO_ROOT": str(ROOT),
    }
    code = """
from pathlib import Path
import os
import c2kv_eval.portable.bcro
import run_c1
parser = run_c1.build_parser()
defaults = {action.dest: action.default for action in parser._actions}
root = Path(os.environ['BCRO_MONOREPO_ROOT'])
assert defaults['portable_root'] == root
assert defaults['sglang_root'] == root / 'third_party/sglang'
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
