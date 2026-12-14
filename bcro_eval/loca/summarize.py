"""Summarize official LOCA success and portable timing/accounting logs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def percentile(values, q):
    values = sorted(float(value) for value in values)
    if not values:
        return None
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return values[low] * (high - position) + values[high] * (position - low)


def stats(values):
    values = [float(value) for value in values if value is not None]
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values) if values else None,
        "p50_ms": percentile(values, 0.50),
        "p95_ms": percentile(values, 0.95),
        "total_ms": sum(values),
    }


def jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def summarize_run(path: Path, method: str, length: str):
    official = json.loads(
        (path / "loca" / "results.json").read_text(encoding="utf-8")
    )
    proxy_rows = []
    for log in ("proxy.jsonl", "full_proxy.jsonl", "racer_proxy.jsonl"):
        proxy_rows.extend(
            row for row in jsonl(path / log) if row.get("status") == "ok"
        )
    gateway = [
        row for row in jsonl(path / "gateway.jsonl")
        if row.get("status") == "ok"
    ]
    route_total = sum(float(row.get("route_ms") or 0.0) for row in gateway)
    server = [row.get("server_ttft_ms") for row in proxy_rows]
    prefill = [row.get("prefill_path_ms") for row in proxy_rows]
    native = [row.get("native_ttft_ms") for row in proxy_rows]
    assemble = [
        float(row.get("assemble_sec") or 0.0) * 1000.0 for row in proxy_rows
    ]
    system = [
        float(server[index]) + float(assemble[index])
        for index in range(min(len(server), len(assemble)))
        if server[index] is not None
    ]
    # Gateway route cost is real online work. Attribute it once per BCRO draft.
    if system and route_total:
        per_request_route = route_total / len(system)
        system = [value + per_request_route for value in system]
    final_ready = [
        float(row.get("wall_sec") or 0.0) * 1000.0 for row in proxy_rows
    ]
    originals = sum(int(row.get("original_tokens") or 0) for row in proxy_rows)
    gists = sum(int(row.get("gist_tokens") or 0) for row in proxy_rows)
    detector_calls = sum(int(row.get("detector_calls") or 0) for row in proxy_rows)
    detector_triggers = sum(int(row.get("recovery_trigger_count") or 0)
                            for row in proxy_rows)
    recovery_count = sum(int(row.get("recovery_count") or 0) for row in proxy_rows)
    recovery_success_count = sum(
        int(row.get("recovery_success_count") or 0) for row in proxy_rows)
    official_summary = official.get("summary") or {}
    selected_racer = sum(
        row.get("selected_arm") == "c2kv_racer" for row in gateway
    )
    all_proxy_rows = [
        row for log in ("proxy.jsonl", "full_proxy.jsonl", "racer_proxy.jsonl")
        for row in jsonl(path / log)
    ]
    prediction_errors = [
        row.get("prediction_error_ms") for row in gateway
        if row.get("prediction_error_ms") is not None
    ]
    return {
        "method": method,
        "length": length,
        "official_completed_task_count": int(official_summary.get("total_success") or 0),
        "official_task_error_count": int(official_summary.get("total_error") or 0),
        "official_task_count": int(
            (official.get("metadata") or {}).get("total_tasks") or 0
        ),
        "official_task_success_rate": official_summary.get("avg_accuracy"),
        "request_count": len(proxy_rows),
        "request_errors": sum(row.get("status") != "ok" for row in all_proxy_rows),
        "draft_prefill_path": stats(prefill),
        "draft_server_ttft": stats(server),
        "draft_native_ttft": stats(native),
        "system_draft_ttft": stats(system),
        "final_action_ready": stats(final_ready),
        "timing_coverage": {
            "prefill_path": sum(value is not None for value in prefill),
            "server_ttft": sum(value is not None for value in server),
            "native_ttft": sum(value is not None for value in native),
            "system_draft": len(system),
            "final_action_ready": len(final_ready),
            "request_rows": len(proxy_rows),
        },
        "history_original_tokens": originals,
        "history_gist_tokens": gists,
        "measured_history_compression": originals / gists if gists else 1.0,
        "detector_calls": detector_calls,
        "detector_trigger_count": detector_triggers,
        "recovery_count": recovery_count,
        "recovery_success_count": recovery_success_count,
        "requested_history_budget_tokens": 256 if method in {"racer", "bcro"} else None,
        "bcro_racer_count": selected_racer,
        "bcro_full_count": len(gateway) - selected_racer,
        "bcro_racer_ratio": selected_racer / len(gateway) if gateway else None,
        "gp_selected_cost_prediction_mae_ms": (
            statistics.mean(abs(float(value)) for value in prediction_errors)
            if prediction_errors else None
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = []
    for method in ("full", "racer", "bcro"):
        for length in ("8k", "16k", "32k"):
            path = args.root / method / length
            if (path / "loca" / "results.json").is_file():
                rows.append(summarize_run(path, method, length))
    full_by_length = {row["length"]: row for row in rows
                      if row["method"] == "full"}
    for row in rows:
        baseline = full_by_length.get(row["length"])
        full_ttft = (baseline or {}).get("draft_server_ttft", {}).get("mean_ms")
        method_ttft = row["draft_server_ttft"].get("mean_ms")
        row["server_ttft_reduction_vs_full"] = (
            1.0 - method_ttft / full_ttft
            if full_ttft and method_ttft is not None else None
        )
        full_accuracy = (baseline or {}).get("official_task_success_rate")
        row["official_accuracy_delta_vs_full"] = (
            row["official_task_success_rate"] - full_accuracy
            if full_accuracy is not None and row["official_task_success_rate"] is not None
            else None
        )
    summary_dir = args.root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    flat = []
    for row in rows:
        flat.append({
            "method": row["method"],
            "length": row["length"],
            "tasks": row["official_task_count"],
            "completed_tasks": row["official_completed_task_count"],
            "task_errors": row["official_task_error_count"],
            "success_rate": row["official_task_success_rate"],
            "server_ttft_mean_ms": row["draft_server_ttft"]["mean_ms"],
            "server_ttft_p50_ms": row["draft_server_ttft"]["p50_ms"],
            "server_ttft_p95_ms": row["draft_server_ttft"]["p95_ms"],
            "native_ttft_mean_ms": row["draft_native_ttft"]["mean_ms"],
            "native_ttft_p50_ms": row["draft_native_ttft"]["p50_ms"],
            "native_ttft_p95_ms": row["draft_native_ttft"]["p95_ms"],
            "system_ttft_mean_ms": row["system_draft_ttft"]["mean_ms"],
            "final_ready_mean_ms": row["final_action_ready"]["mean_ms"],
            "prefill_timing_count": row["timing_coverage"]["prefill_path"],
            "server_timing_count": row["timing_coverage"]["server_ttft"],
            "native_timing_count": row["timing_coverage"]["native_ttft"],
            "history_compression": row["measured_history_compression"],
            "server_ttft_reduction_vs_full": row["server_ttft_reduction_vs_full"],
            "accuracy_delta_vs_full": row["official_accuracy_delta_vs_full"],
            "detector_calls": row["detector_calls"],
            "detector_trigger_count": row["detector_trigger_count"],
            "recovery_count": row["recovery_count"],
            "recovery_success_count": row["recovery_success_count"],
            "bcro_racer_ratio": row["bcro_racer_ratio"],
            "gp_mae_ms": row["gp_selected_cost_prediction_mae_ms"],
            "request_errors": row["request_errors"],
        })
    with (summary_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(flat[0]) if flat else ["method"]
        )
        writer.writeheader()
        writer.writerows(flat)
    print(f"wrote {len(rows)} LOCA rows to {summary_dir}")


if __name__ == "__main__":
    main()
