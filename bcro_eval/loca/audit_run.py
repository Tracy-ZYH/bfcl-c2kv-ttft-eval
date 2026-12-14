"""CPU-only audit for an official LOCA run.

This module deliberately audits saved artifacts only.  It does not contact the
model server, execute tools, or infer correctness from model text.  Parser
errors are attributed to the server log because the current proxy log stores
only successfully normalized responses.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PARSE_RE = re.compile(r"Failed to parse JSON part:|JSON parse error")
UNKNOWN_TOOL_RE = re.compile(
    r"Model attempted to call undefined function:\s*([^\s]+)", re.I
)
SCHEMA_RE = re.compile(
    r"schema\s+(?:validation\s+)?(?:failed|error)|invalid\s+arguments|"
    r"missing\s+required|validation\s+error",
    re.I,
)
EXEC_ERROR_RE = re.compile(
    r"(?:^|\b)(?:error|exception|traceback|failed|failure)(?:\b|:)", re.I
)
MAX_STEP_RE = re.compile(
    r"max(?:imum)?[_ -]?(?:steps|tool uses)|step limit|too many steps",
    re.I,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            rows.append({"_invalid_jsonl_line": number})
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _walk_states(payload: Any) -> Iterable[tuple[str, str, dict[str, Any]]]:
    if not isinstance(payload, dict):
        return
    for config_name, states in payload.items():
        if not isinstance(states, dict):
            continue
        for state_name, state in states.items():
            if isinstance(state, dict):
                yield str(config_name), str(state_name), state


def _calls(state: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in state.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                result.append(call)
    return result


def _tool_failures(state: dict[str, Any]) -> int:
    count = 0
    for message in state.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False)
        text = str(content or "")
        if EXEC_ERROR_RE.search(text) or '"isError":true' in text:
            count += 1
    return count


def _early_claims(state: dict[str, Any]) -> int:
    assistant_messages = [
        message for message in state.get("messages") or []
        if isinstance(message, dict) and message.get("role") == "assistant"
    ]
    claims = 0
    for index, message in enumerate(assistant_messages):
        calls = message.get("tool_calls") or []
        has_claim = any(
            "claim_done" in str(((call.get("function") or {}).get("name") or "")).lower()
            for call in calls if isinstance(call, dict)
        )
        later_calls = any(
            (later.get("tool_calls") or [])
            for later in assistant_messages[index + 1:]
            if isinstance(later, dict)
        )
        claims += int(has_claim and later_calls)
    return claims


def _trajectory_counts(state: dict[str, Any]) -> Counter:
    calls = _calls(state)
    names = [
        str(((call.get("function") or {}).get("name") or ""))
        for call in calls
    ]
    metrics = state.get("metrics") or {}
    events = state.get("events") or {}
    return Counter({
        "tool_calls": len(calls),
        "claim_done": sum("claim_done" in name.lower() for name in names),
        "early_claim_done": _early_claims(state),
        "tool_execution_failures": _tool_failures(state),
        "generation_truncations": sum(
            str(message.get("finish_reason") or "").lower() == "length"
            for message in state.get("messages") or []
            if isinstance(message, dict)
        ),
        "context_truncations": sum(
            len(value) if isinstance(value, list) else int(bool(value))
            for value in events.values()
            if isinstance(events, dict) and "trim" in str(value).lower()
        ),
        "max_step_terminations": int(
            bool(metrics.get("termination_reason") and MAX_STEP_RE.search(
                str(metrics.get("termination_reason"))
            ))
        ),
        "correct_tasks": int(float(metrics.get("accuracy") or 0.0) >= 1.0),
    })


def _proxy_counts(rows: list[dict[str, Any]]) -> Counter:
    return Counter({
        "requests": len(rows),
        "request_errors": sum(row.get("status") != "ok" for row in rows),
        "generation_truncations": sum(
            str(row.get("finish_reason") or "").lower() == "length"
            for row in rows
        ),
    })


def _log_counts(path: Path) -> tuple[Counter, Counter]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    lines = text.splitlines()
    counts = Counter({
        "json_parse_failures": sum(bool(PARSE_RE.search(line)) for line in lines),
        "schema_failures_observed": sum(bool(SCHEMA_RE.search(line)) for line in lines),
        "max_step_terminations": sum(bool(MAX_STEP_RE.search(line)) for line in lines),
        "malformed_arguments_equal": sum("arguments={" in line for line in lines),
        "malformed_arguments_missing_colon": sum(
            '"arguments":{"' in line and '"content"' in line
            for line in lines
        ),
    })
    unknown = Counter()
    for line in lines:
        match = UNKNOWN_TOOL_RE.search(line)
        if match:
            unknown[match.group(1)] += 1
    return counts, unknown


def audit(root: Path) -> dict[str, Any]:
    server_counts, unknown_tools = _log_counts(root / "servers" / "shared.log")
    lengths: dict[str, Any] = {}
    task_types: dict[str, Any] = {}
    all_proxy = Counter()
    all_traj = Counter()

    for length in ("8k", "16k", "32k"):
        base = root / "full" / length
        trajectories = _read_json(base / "loca" / "all_trajectories.json")
        states = list(_walk_states(trajectories))
        proxy = _read_jsonl(base / "proxy.jsonl")
        proxy_counts = _proxy_counts(proxy)
        counts = Counter()
        for config_name, state_name, state in states:
            row = _trajectory_counts(state)
            counts.update(row)
            task_types.setdefault(config_name, Counter()).update(row)
        counts.update(proxy_counts)
        lengths[length] = dict(counts)
        all_proxy.update(proxy_counts)
        all_traj.update({key: value for key, value in counts.items()})

    task_type_rows = {
        name: dict(values) for name, values in sorted(task_types.items())
    }
    return {
        "run": str(root),
        "audit_scope": {
            "lengths": ["8k", "16k", "32k"],
            "task_types": len(task_type_rows),
            "source": "saved trajectories, proxy JSONL, shared server log",
        },
        "global": {
            **dict(all_traj),
            **dict(server_counts),
            "unknown_tool_names": dict(unknown_tools),
            "invalid_tool_name_count": sum(unknown_tools.values()),
            "invalid_tool_name_status": (
                "observed in server log" if unknown_tools else "none observed"
            ),
        },
        "by_length": lengths,
        "by_task_type": task_type_rows,
        "timing_coverage": {
            "prefill_path": "missing in all Full proxy rows",
            "server_ttft": "missing in all Full proxy rows",
            "native_ttft": "not present in saved Full proxy rows",
            "final_action_ready": "wall_sec present and summarized separately",
        },
        "interpretation": {
            "json_parse_stage": "server parser received malformed generated text; proxy rows contain only normalized successes",
            "schema_stage": "cannot infer exact per-call schema failures from current artifacts; server log count is diagnostic only",
            "tool_execution_stage": "counted from saved tool-message error-like payloads, not from official score",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (args.out / "by_length.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = report["by_length"]
        fields = sorted({key for row in rows.values() for key in row})
        writer = csv.DictWriter(handle, fieldnames=["length", *fields])
        writer.writeheader()
        for length, row in rows.items():
            writer.writerow({"length": length, **row})
    print(json.dumps(report["global"], indent=2, ensure_ascii=False))
    print(f"wrote {args.out / 'audit.json'}")


if __name__ == "__main__":
    main()
