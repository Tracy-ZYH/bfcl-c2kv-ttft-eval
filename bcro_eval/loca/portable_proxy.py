"""LOCA boundary adapter around the existing portable proxy.

Only the LOCA process is patched. The shared six-backend proxy remains
unchanged. The initial user task/environment description stays raw while
completed assistant/tool interactions can be represented by C2KV gists.
"""
from __future__ import annotations

import json

from typing import Any, Mapping

from .contract import AGENT_SYSTEM_PROMPT_SHA256, with_agent_system_prompt
from .features import split_loca_messages

from c2kv_eval.portable import proxy as portable


_MARKER = "_bcro_loca_protected_environment"
_ORIGINAL_ASSEMBLE = portable._assemble
_ORIGINAL_POST_JSON = portable._post_json
HISTORY_BUDGET = 256
INITIAL_TOOL_CHOICE = "required"
LATER_TOOL_CHOICE = "auto"
COMPLETION_TOOL_MARKER = "claim_done"


def _is_initial_decision(messages: list[Mapping[str, Any]]) -> bool:
    """True before the model has produced or observed any trajectory event."""
    return not any(
        message.get("role") in {"assistant", "tool"} for message in messages
    )



def _completion_tool_name(tools: Any) -> str | None:
    """Return the unique official LOCA completion tool, if present."""
    names = []
    for tool in tools or []:
        if not isinstance(tool, Mapping):
            continue
        function = tool.get("function")
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        if isinstance(name, str) and COMPLETION_TOOL_MARKER in name.lower():
            names.append(name)
    unique = list(dict.fromkeys(names))
    return unique[0] if len(unique) == 1 else None


def _terminal_without_tool_reason(response: Any) -> str | None:
    """Return stop/length for a successful terminal response without tools."""
    if not isinstance(response, Mapping) or response.get("object") == "error":
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, Mapping):
        return None
    finish_reason = choice.get("finish_reason")
    if finish_reason not in {"stop", "length"}:
        return None
    message = choice.get("message")
    if not isinstance(message, Mapping) or (message.get("tool_calls") or []):
        return None
    return str(finish_reason)


def _truncated_retry_payload(
    staged: Mapping[str, Any], reason: str,
) -> dict[str, Any]:
    """Retry the same decision after generation truncation."""
    retry = dict(staged)
    context = dict(retry.get("c2kv_eval_context") or {})
    context.update({
        "loca_request_phase": "generation_retry",
        "loca_generation_retry": True,
        "loca_generation_retry_reason": reason,
    })
    retry["c2kv_eval_context"] = context
    for key in ("max_completion_tokens", "max_tokens"):
        value = retry.get(key)
        if isinstance(value, int) and value > 0:
            retry[key] = min(value * 2, 16384)
            break
    return retry


def _truncated_without_completion_reason(response: Any) -> str | None:
    """Retry a truncated non-completion tool response once."""
    if not isinstance(response, Mapping) or response.get("object") == "error":
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, Mapping) or choice.get("finish_reason") != "length":
        return None
    message = choice.get("message")
    if not isinstance(message, Mapping):
        return "length"
    calls = message.get("tool_calls") or []
    if any(COMPLETION_TOOL_MARKER in str(((call.get("function") or {}).get("name") or "")).lower() for call in calls if isinstance(call, Mapping)):
        return None
    return "length"


def _completion_retry_payload(
    staged: Mapping[str, Any], completion_tool: str, reason: str,
) -> dict[str, Any]:
    """Force one model-authored completion call after a terminal no-tool reply."""
    retry = dict(staged)
    retry["tool_choice"] = {
        "type": "function", "function": {"name": completion_tool},
    }
    eval_context = dict(retry.get("c2kv_eval_context") or {})
    eval_context.update({
        "loca_request_phase": "completion_retry",
        "loca_completion_retry": True,
        "loca_completion_tool": completion_tool,
        "loca_completion_retry_reason": reason,
    })
    retry["c2kv_eval_context"] = eval_context
    return retry


def _has_state_change_tool_call(messages: list[Mapping[str, Any]]) -> bool:
    """Detect a preceding model-authored state-changing tool call."""
    mutation_words = (
        "write", "update", "create", "delete", "remove", "append",
        "insert", "fill", "edit", "modify", "set_", "move", "send",
    )
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = str(function.get("name") or "").lower()
            if any(word in name for word in mutation_words):
                return True
    return False


def _incomplete_claim_retry_payload(staged: Mapping[str, Any]) -> dict[str, Any]:
    """Ask the model to continue once after a premature completion claim."""
    retry = dict(staged)
    retry["messages"] = list(staged.get("messages") or []) + [{
        "role": "system",
        "content": (
            "The task is not complete yet. Continue using the provided tools "
            "to perform every requested state change. Do not call claim_done "
            "until the requested files or external state have actually been "
            "updated."
        ),
    }]
    retry["tool_choice"] = "auto"
    context = dict(retry.get("c2kv_eval_context") or {})
    context.update({
        "loca_request_phase": "incomplete_claim_retry",
        "loca_incomplete_claim_retry": True,
    })
    retry["c2kv_eval_context"] = context
    return retry


def _apply_semantic_budget(
    out: list[dict[str, Any]],
    counts: dict[str, Any],
    budget: int = HISTORY_BUDGET,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = list(counts.get("compressed_records") or [])
    if not records:
        counts["requested_history_budget"] = budget
        counts["actual_history_tokens"] = 0
        return out, counts
    selected = [records[0]]
    used = int(records[0]["record"].get("gist_len") or 0)
    if used > budget:
        raise ValueError(
            f"first LOCA semantic unit needs {used} gist tokens; budget={budget}"
        )
    for record in reversed(records[1:]):
        size = int(record["record"].get("gist_len") or 0)
        if used + size <= budget:
            selected.append(record)
            used += size
    selected.sort(key=lambda record: int(record["out_index"]))
    selected_ids = {id(record) for record in selected}
    removed_indices = {int(record["out_index"]) for record in records
                       if id(record) not in selected_ids}
    old_current = int(counts.get("current_start_out_index") or len(out))
    filtered = [message for index, message in enumerate(out)
                if index not in removed_indices]
    for record in selected:
        old_index = int(record["out_index"])
        record["out_index"] = old_index - sum(
            index < old_index for index in removed_indices)
    counts["compressed_records"] = selected
    counts["gist_tokens"] = used
    counts["original_tokens"] = sum(
        int(record["record"].get("original_seq_len") or 0)
        for record in selected)
    counts["n_gist_messages"] = len(selected)
    counts["n_docs"] = len(selected)
    counts["compressed"] = len(selected)
    counts["dropped_docs"] = (
        int(counts.get("dropped_docs") or 0) + len(records) - len(selected)
    )
    counts["current_start_out_index"] = old_current - sum(
        index < old_current for index in removed_indices)
    counts["requested_history_budget"] = budget
    counts["actual_history_tokens"] = used
    counts["semantic_unit_budget_policy"] = "first_plus_recent_complete_units"
    return filtered, counts


def _loca_semantic_units(
    messages: list[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expose completed interactions, never the long initial environment."""
    _scaffold, history, _current = split_loca_messages(messages)
    units = []
    for index, message in enumerate(history):
        content = message.get("content")
        if isinstance(content, str) and content:
            units.append({
                "unit_id": f"loca-history-{index}", "turn_id": index,
                "role": message.get("role"), "content": content,
                "original_token_span": None,
            })
    return units


def _loca_history_error_reason(
    messages: list[Mapping[str, Any]],
) -> str | None:
    """Return a visible tool failure that makes compressed replay unsafe.

    LOCA filesystem and MCP errors are part of the observable trajectory. A
    gist made after such an error can hide the exact recovery context and lead
    to repeated calls against the same invalid path. This is deliberately a
    narrow adapter-level guard: it does not inspect task IDs, answers, or
    checker state.
    """
    needles = (
        "tool execution error",
        "access denied",
        "path outside allowed directories",
        "failed to get response after multiple retries",
        "invalid filename",
    )
    for message in messages:
        if message.get("role") != "tool":
            continue
        content = str(message.get("content") or "")
        lowered = content.lower()
        for needle in needles:
            if needle in lowered:
                return needle
    return None


def _loca_assemble(messages: list[dict[str, Any]], arm, timeout: int = 600):
    if not getattr(arm, "compress_history", False):
        return _ORIGINAL_ASSEMBLE(messages, arm, timeout)
    _scaffold, history, _current = split_loca_messages(messages)
    if not history:
        # A no-history Racer draft must be byte-for-byte the Full draft path.
        return _ORIGINAL_ASSEMBLE(messages, arm, timeout)
    error_reason = _loca_history_error_reason(messages)
    if error_reason:
        # Preserve the exact observable tool/error trajectory. Compressing
        # after an execution error can hide the failed path and cause the
        # agent to repeat it; this fallback is LOCA-only and fail-closed.
        out, counts = _ORIGINAL_ASSEMBLE(
            messages, portable.FULL_ASSEMBLY, timeout
        )
        counts["loca_compression_fallback"] = "full_raw_after_tool_error"
        counts["loca_compression_fallback_reason"] = error_reason
        counts["loca_compression_fallback_preserves_history"] = True
        return out, counts
    staged = [dict(message) for message in messages]
    protected_index = next(
        (index for index, message in enumerate(staged)
         if message.get("role") == "user"),
        None,
    )
    if protected_index is None:
        raise ValueError("LOCA request lacks its initial user task scaffold")
    staged[protected_index]["role"] = "system"
    staged[protected_index][_MARKER] = True
    out, counts = _ORIGINAL_ASSEMBLE(staged, arm, timeout)
    restored = 0
    for message in out:
        if message.pop(_MARKER, False):
            message["role"] = "user"
            restored += 1
    if restored != 1:
        raise ValueError(
            f"LOCA protected scaffold restoration expected 1, got {restored}"
        )
    counts["system_raw"] = max(0, int(counts.get("system_raw") or 0) - 1)
    out, counts = _apply_semantic_budget(out, counts)
    counts["loca_environment_raw"] = 1
    return out, counts


def _deterministic_post_json(path, payload, timeout, *args, **kwargs):
    staged = dict(payload)
    initial_decision = False
    completion_tool = None
    if str(path).endswith("/v1/chat/completions"):
        incoming_messages = staged.get("messages") or []
        initial_decision = _is_initial_decision(incoming_messages)
        staged["messages"] = with_agent_system_prompt(incoming_messages)
        eval_context = dict(staged.get("c2kv_eval_context") or {})
        eval_context["loca_agent_system_prompt_sha256"] = AGENT_SYSTEM_PROMPT_SHA256
        eval_context["loca_initial_decision"] = initial_decision
        has_tools = bool(staged.get("tools"))
        tool_choice = (
            INITIAL_TOOL_CHOICE if initial_decision else LATER_TOOL_CHOICE
        )
        eval_context["loca_tool_choice_forced"] = has_tools and initial_decision
        eval_context["loca_tool_choice"] = tool_choice if has_tools else None
        staged["c2kv_eval_context"] = eval_context
        if has_tools:
            staged["tool_choice"] = tool_choice
        staged["temperature"] = 0.0
        staged["top_p"] = 1.0
        staged["seed"] = 0
        completion_tool = _completion_tool_name(staged.get("tools"))
    response = _ORIGINAL_POST_JSON(path, staged, timeout, *args, **kwargs)
    if str(path).endswith("/v1/chat/completions"):
        choices = response.get("choices") if isinstance(response, Mapping) else None
        message = choices[0].get("message") if choices else None
        calls = (message.get("tool_calls") or []) if isinstance(message, Mapping) else []
        has_claim = COMPLETION_TOOL_MARKER in json.dumps(response, ensure_ascii=False).lower() or any(
            COMPLETION_TOOL_MARKER in str(
                ((call.get("function") or {}).get("name") or "")
            ).lower()
            for call in calls if isinstance(call, Mapping)
        )
        context = staged.get("c2kv_eval_context") or {}
        if (
            has_claim
            and not context.get("loca_incomplete_claim_retry")
            and not _has_state_change_tool_call(staged.get("messages") or [])
        ):
            response = _ORIGINAL_POST_JSON(
                path, _incomplete_claim_retry_payload(staged),
                timeout, *args, **kwargs
            )
    truncated_reason = _truncated_without_completion_reason(response)
    if truncated_reason and not initial_decision:
        return _ORIGINAL_POST_JSON(
            path, _truncated_retry_payload(staged, truncated_reason),
            timeout, *args, **kwargs
        )
    terminal_reason = _terminal_without_tool_reason(response)
    if (
        completion_tool
        and not initial_decision
        and terminal_reason
    ):
        # Convert a terminal no-tool reply into the explicit completion action
        # required by LOCA. The retry is model-authored and receives no task
        # answer, checker state, or synthetic tool arguments.
        retry = _completion_retry_payload(
            staged, completion_tool, terminal_reason
        )
        return _ORIGINAL_POST_JSON(path, retry, timeout, *args, **kwargs)
    return response


def main(argv=None):
    portable._assemble = _loca_assemble
    portable._post_json = _deterministic_post_json
    portable.semantic_units = _loca_semantic_units
    portable.main(argv)


if __name__ == "__main__":
    main()
