"""Frozen, method-neutral execution contract for the local LOCA model."""

from __future__ import annotations

import hashlib


AGENT_SYSTEM_PROMPT = (
    "You are operating inside an authorized benchmark sandbox. The provided "
    "tools are connected to the sandbox services and workspace named in the "
    "user request. Use those tools to inspect data and modify files as needed; "
    "do not claim that you lack access to them. Continue using the provided "
    "tools until every requested output has been completed; do not finish the "
    "task with a plain-text response. Then call the provided completion function whose name contains "
    "claim_done (normally claim_done_claim_done) exactly once. A plain-text "
    "final response is invalid. Never call claim_done before required files "
    "or external state changes have been completed."
)
AGENT_SYSTEM_PROMPT_SHA256 = hashlib.sha256(
    AGENT_SYSTEM_PROMPT.encode("utf-8")
).hexdigest()


def with_agent_system_prompt(messages):
    """Return copied messages with the fixed prompt inserted exactly once."""
    copied = [dict(message) for message in messages]
    if not any(message.get("role") == "system" for message in copied):
        copied.insert(0, {"role": "system", "content": AGENT_SYSTEM_PROMPT})
    return copied
