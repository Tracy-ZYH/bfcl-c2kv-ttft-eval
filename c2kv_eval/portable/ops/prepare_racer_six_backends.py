#!/usr/bin/env python3
"""Build fixed BFCL Long manifests and audit the six-backend experiment.

CPU only. This deliberately refuses to claim paper fidelity where the local
portable contract has not established the paper's 21.45x budget mapping.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "bfcl_eval/data/BFCL_v4_multi_turn_long_context.json"
CONFIG = ROOT / "artifacts/racer_six_backends/config.json"
OUT = ROOT / "artifacts/racer_six_backends"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict) or not row.get("id"):
                    raise ValueError(f"invalid BFCL row {line_no}")
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-known-blockers", action="store_true")
    parser.add_argument("--profile", choices=("portable", "paper-b256", "rebuttal-a100"), default="portable")
    parser.add_argument("--arms", default=None, help="comma-separated selected arms")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.profile == "rebuttal-a100":
        from c2kv_eval.paper_b256.rebuttal import references, summary
        print(json.dumps(summary(references().values()), indent=2))
        return
    if args.profile == "paper-b256":
        from c2kv_eval.paper_b256.reference import table
        print(json.dumps(table(), indent=2))
        return
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = load_jsonl(DATA)
    ids = [str(row["id"]) for row in rows]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise SystemExit(f"expected 200 unique BFCL Long IDs, got {len(ids)}")
    expected = [f"multi_turn_long_context_{index}" for index in range(200)]
    if ids != expected:
        raise SystemExit("official BFCL Long order/IDs differ from 0..199")

    # Outcome-independent, evenly spaced ordinal sample over the official
    # category. This is fixed before any model result is observed.
    smoke_indices = [0, 22, 44, 66, 88, 111, 133, 155, 177, 199]
    smoke_ids = [ids[index] for index in smoke_indices]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "task_ids.200.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    (output_dir / "task_ids.smoke10.txt").write_text(
        "\n".join(smoke_ids) + "\n", encoding="utf-8")

    from c2kv_eval.portable.arms import ARMS, get_arm
    supported = config["supported_smoke_arms"]
    selected_arms = None
    if args.arms is not None:
        selected_arms = [item.strip() for item in args.arms.split(",")]
        if not all(selected_arms) or len(set(selected_arms)) != len(selected_arms):
            raise SystemExit("selected arms must be non-empty and unique")
        unknown = [item for item in selected_arms if item not in ARMS]
        if unknown:
            raise SystemExit(f"unknown selected arms: {unknown}")
        supported = selected_arms
    missing = [name for name in supported if name not in ARMS]
    if missing:
        raise SystemExit(f"missing registered arms: {missing}")
    arm_audit = {}
    for name in supported:
        arm = get_arm(name)
        history = arm.history_kv or {}
        arm_audit[name] = {
            "racer": bool(arm.racer),
            "c2kv_ratio": arm.ratio if arm.compress_history else None,
            "history_method": history.get("method"),
            "history_retention_ratio": history.get("retention_ratio"),
            "persistent_session": history.get("persistent_session"),
            "history_backend": history.get("backend"),
            "state_preserving_recovery": history.get("state_preserving_recovery"),
        }
    detector = ROOT / config["detector_artifact"]
    if not detector.is_file():
        raise SystemExit(f"missing frozen detector: {detector}")
    commit_core = ROOT / "third_party/sglang/srt/mem_cache/commitkv.py"
    commit_serving = ROOT / "third_party/sglang/srt/mem_cache/history_kv_reference.py"
    persistent_union = (
        ROOT / "third_party/sglang/srt/mem_cache/persistent_history_recovery.py"
    )
    recovery_source = (ROOT / "c2kv_eval/portable/request_recovery.py").read_text(encoding="utf-8")
    recovery_fallback = (
        'config["backend"] = "repair_extract"' in recovery_source
        and 'config["persistent_session"] = False' in recovery_source
    )
    all_blocked = dict(config["blocked_arms"])
    physical_racer_arms = {
        name for name, audit in arm_audit.items()
        if audit["racer"] and audit["history_backend"] == "physical_eviction"
    }
    selected_blocked = {}
    if selected_arms is None:
        selected_blocked = all_blocked
    else:
        if "commitkv_racer" in selected_arms and "commitkv_racer" in all_blocked:
            selected_blocked["commitkv_racer"] = all_blocked["commitkv_racer"]
        if physical_racer_arms.intersection(selected_arms):
            if "physical_backend_racer_recovery" in all_blocked:
                selected_blocked["physical_backend_racer_recovery"] = all_blocked["physical_backend_racer_recovery"]
    report = {
        "status": "prepared_with_known_blockers" if selected_blocked else "ready",
        "category": config["category"],
        "task_count": len(ids),
        "smoke_ids": smoke_ids,
        "detector": str(detector),
        "detector_threshold": config["detector_threshold"],
        "commitkv_core_present": commit_core.is_file(),
        "commitkv_serving_present": commit_serving.is_file(),
        "commitkv_portable_arm_present": "commitkv" in ARMS,
        "repair_extract_fallback_forbidden": not recovery_fallback,
        "persistent_union_primitive_present": persistent_union.is_file(),
        "physical_racer_recovery_state_preserved": False,
        "paper_21_45x_mapping_resolved": False,
        "budget_note": (
            "Current portable physical-KV controls retain 25% of completed-history "
            "tokens (nominal 4x history compression). This is not the paper's "
            "21.45x effective-compression definition."
        ),
        "implementation_fidelity": {
            "streamingllm": "persistent physical recent-suffix retention",
            "h2o": "persistent globalized attention/recent retention; not original per-head artifact",
            "snapkv": "persistent shared/globalized retained set; not independent per-head/layer Top-K",
            "pyramidkv": "layer-weighted selection globalized to a shared keep set",
            "c2kv": "8x trained gist-KV path",
            "commitkv": "paper tensor core, persistent serving lifecycle, and CommitKV Only portable bridge present"
        },
        "arms": arm_audit,
        "selected_arms": selected_arms,
        "all_blocked_arms": all_blocked,
        "blocked_arms": selected_blocked,
    }
    (output_dir / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if selected_blocked and not args.allow_known_blockers:
        raise SystemExit(
            "selected arms have known blockers; rerun with --allow-known-blockers "
            "only for diagnostic implementation smoke; formal recovery remains fail-closed"
        )


if __name__ == "__main__":
    main()
