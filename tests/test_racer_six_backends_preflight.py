import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_preflight_supported_matrix_and_manifests():
    command = [
        sys.executable,
        str(ROOT / "c2kv_eval/portable/ops/prepare_racer_six_backends.py"),
        "--allow-known-blockers",
    ]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    audit = json.loads(
        (ROOT / "artifacts/racer_six_backends/audit.json").read_text()
    )
    assert audit["task_count"] == 200
    assert len(audit["smoke_ids"]) == 10
    assert audit["commitkv_core_present"] is True
    assert audit["commitkv_serving_present"] is True
    assert audit["commitkv_portable_arm_present"] is True
    assert audit["repair_extract_fallback_forbidden"] is True
    assert audit["persistent_union_primitive_present"] is True
    assert audit["physical_racer_recovery_state_preserved"] is False
    assert audit["paper_21_45x_mapping_resolved"] is False
    assert len(audit["arms"]) == 12  # Full + five backend pairs + CommitKV Only.
    for name, row in audit["arms"].items():
        assert row["racer"] == name.endswith("_racer")
