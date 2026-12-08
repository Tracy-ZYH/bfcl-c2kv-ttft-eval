"""LOCA-specific observable features for the frozen BCRO router.

LOCA has one initial user message containing both the task and the generated
environment description. Later interaction is primarily assistant/tool turns.
That initial message is protected scaffold, not completed interaction history.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from c2kv_eval.portable.gp_sjcs import _RESOURCE, _overlap, _render_len, _words


def split_loca_messages(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    copied = [dict(message) for message in messages]
    first_user = next(
        (index for index, message in enumerate(copied)
         if message.get("role") == "user"),
        len(copied),
    )
    scaffold = copied[: first_user + 1]
    interaction = copied[first_user + 1 :]
    if not interaction:
        return scaffold, [], scaffold

    # The latest tool observation is visible to the current decision and must
    # remain raw. Everything before its producing action is completed history.
    current_start = len(interaction)
    for index in range(len(interaction) - 1, -1, -1):
        if interaction[index].get("role") in {"tool", "user"}:
            current_start = index
            break
    history = interaction[:current_start]
    current = scaffold + interaction[current_start:]
    return scaffold, history, current


def extract_loca_features(
    payload: Mapping[str, Any], tokenizer: Any,
) -> dict[str, float]:
    messages = [dict(message) for message in payload.get("messages") or []]
    tools = [dict(tool) for tool in payload.get("tools") or []]
    scaffold, history, current = split_loca_messages(messages)

    l_total = _render_len(tokenizer, messages, tools)
    without_tools = _render_len(tokenizer, messages, None)
    l_tool = max(0, l_total - without_tools)
    history_text = "\n".join(
        json.dumps(message, ensure_ascii=False, sort_keys=True)
        for message in history
    )
    l_hist = (
        len(tokenizer.encode(history_text, add_special_tokens=False))
        if history_text else 0
    )

    query_text = "\n".join(
        str(message.get("content") or "")
        for message in current
        if message.get("role") in {"user", "tool"}
    )
    query_terms = _words(query_text)
    tool_scores: list[float] = []
    tool_terms: set[str] = set()
    param_terms: set[str] = set()
    for tool in tools:
        function = tool.get("function") or {}
        terms = _words(function)
        tool_terms |= terms
        param_terms |= _words(function.get("parameters") or {})
        tool_scores.append(_overlap(query_terms, terms))

    history_units = [
        _words(message) for message in history
        if message.get("content") is not None or message.get("tool_calls")
    ]
    history_scores = [_overlap(query_terms, terms) for terms in history_units]
    history_terms = set().union(*history_units) if history_units else set()
    resource_terms = {term.lower() for term in _RESOURCE.findall(query_text)}
    dependency_terms = param_terms | resource_terms
    denominator = max(1, len(dependency_terms) + len(tool_terms))
    d_cross = min(
        1.0,
        (2 * len(dependency_terms & history_terms)
         + len(tool_terms & history_terms)) / denominator,
    )
    scope = l_tool + l_hist
    return {
        "L_total": float(l_total),
        "L_tool": float(l_tool),
        "L_hist": float(l_hist),
        "rho_tool": float(l_tool / scope) if scope else 0.0,
        "S_tool": max(tool_scores, default=0.0),
        "S_hist": max(history_scores, default=0.0),
        "D_cross": float(d_cross),
        "loca_scaffold_messages": float(len(scaffold)),
        "loca_history_messages": float(len(history)),
    }
