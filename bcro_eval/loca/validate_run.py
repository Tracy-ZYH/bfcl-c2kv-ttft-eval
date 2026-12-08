"""Fail closed when the official LOCA CLI records task execution errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{number}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _official_completion_calls(results_path: Path) -> dict[str, int]:
    """Read completion calls from the official per-task trajectory output."""
    trajectory_path = results_path.with_name("all_trajectories.json")
    if not trajectory_path.is_file():
        raise RuntimeError(
            f"LOCA completion telemetry is missing: {trajectory_path}"
        )
    payload = json.loads(trajectory_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"LOCA completion telemetry is invalid: {trajectory_path}"
        )

    completions: dict[str, int] = {}
    for config_name, states in payload.items():
        if not isinstance(states, dict):
            continue
        for state_name, state in states.items():
            if not isinstance(state, dict):
                continue
            messages = state.get("messages")
            if not isinstance(messages, list):
                conversation = state.get("conversation") or {}
                messages = conversation.get("messages")
            if not isinstance(messages, list):
                continue
            task_key = f"{config_name}/{state_name}"
            completions[task_key] = sum(
                "claim_done" in str(
                    ((call.get("function") or {}).get("name") or "")
                ).lower()
                for message in messages
                if isinstance(message, dict)
                for call in (message.get("tool_calls") or [])
                if isinstance(call, dict)
            )
    if not completions:
        raise RuntimeError(
            f"LOCA completion telemetry has no task trajectories: {trajectory_path}"
        )
    return completions


def validate(
    results_path: Path,
    request_logs: list[Path],
    require_tool_calls: bool = False,
    require_completion_tool: bool = False,
) -> dict[str, int]:
    official = json.loads(results_path.read_text(encoding="utf-8"))
    metadata = official.get("metadata") or {}
    summary = official.get("summary") or {}
    tasks = int(metadata.get("total_tasks") or 0)
    completed = int(summary.get("total_success") or 0)
    errors = int(summary.get("total_error") or 0)
    if tasks <= 0:
        raise ValueError(f"LOCA run has no tasks: {results_path}")
    if errors or completed != tasks:
        raise RuntimeError(
            f"LOCA task execution failed: tasks={tasks}, completed={completed}, "
            f"errors={errors}; see {results_path}"
        )

    tool_calls = float(summary.get("avg_tool_calls") or 0.0)
    if require_tool_calls and tool_calls <= 0:
        raise RuntimeError(
            f"LOCA smoke made no tool calls; model/tool contract is inactive: {results_path}"
        )

    rows = [row for path in request_logs for row in _jsonl(path)]
    request_errors = sum(row.get("status") != "ok" for row in rows)
    request_count = sum(row.get("status") == "ok" for row in rows)
    if request_errors:
        raise RuntimeError(f"portable request errors={request_errors}")
    if request_count <= 0:
        raise RuntimeError("LOCA completed without any successful model requests")

    completion_calls = sum(
        "claim_done" in str(name).lower()
        for row in rows if row.get("status") == "ok"
        for name in (row.get("native_tool_names") or [])
    )
    if require_completion_tool:
        official_completions = _official_completion_calls(results_path)
        if len(official_completions) != tasks:
            raise RuntimeError(
                "LOCA completion telemetry is incomplete: "
                f"tasks={tasks}, trajectories={len(official_completions)}"
            )
        missing = sorted(
            task for task, count in official_completions.items() if count <= 0
        )
        if missing:
            raise RuntimeError(
                "LOCA tasks ended without claim_done: "
                f"missing_tasks={len(missing)}; first={missing[0]}"
            )
        completion_calls = sum(official_completions.values())
    return {
        "tasks": tasks, "requests": request_count, "errors": errors,
        "completion_calls": completion_calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--request-log", type=Path, action="append", default=[])
    parser.add_argument("--require-tool-calls", action="store_true")
    parser.add_argument("--require-completion-tool", action="store_true")
    args = parser.parse_args()
    counts = validate(
        args.results, args.request_log,
        require_tool_calls=args.require_tool_calls,
        require_completion_tool=args.require_completion_tool,
    )
    print(f"LOCA run validation: PASS {counts}")


if __name__ == "__main__":
    main()
