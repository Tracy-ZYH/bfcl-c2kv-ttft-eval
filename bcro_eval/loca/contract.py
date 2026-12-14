"""Frozen, method-neutral execution contract for the local LOCA model."""

from __future__ import annotations

import hashlib


AGENT_SYSTEM_PROMPT = (
    "You are operating inside an authorized benchmark sandbox. The provided "
    "tools are connected to the sandbox services and workspace named in the "
    "user request. Use those tools to inspect data and modify files as needed; "
    "do not claim that you lack access to them. Continue using the provided "
    "tools until every requested output has been completed. Use the provided "
    "completion function when the task is complete, but do not call it before "
    "required files or external state changes have been completed. A plain-text "
    "response is allowed to be scored as a normal task outcome."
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
