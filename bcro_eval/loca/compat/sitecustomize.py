"""Process-local compatibility hooks for the pinned LOCA runtime."""

from __future__ import annotations

import inspect
import os
from urllib.parse import urlsplit


def _patch_fastmcp_stdio_transport() -> None:
    try:
        from fastmcp.client import transports
    except ImportError:
        return

    original = transports.StdioTransport
    if "log_file" in inspect.signature(original).parameters:
        return

    class CompatibleStdioTransport(original):
        """Accept LOCA's legacy log_file argument on FastMCP 2.11."""

        def __init__(
            self,
            command: str,
            args: list[str],
            env: dict[str, str] | None = None,
            cwd: str | None = None,
            keep_alive: bool | None = None,
            log_file: object | None = None,
        ) -> None:
            del log_file
            super().__init__(
                command=command,
                args=args,
                env=env,
                cwd=cwd,
                keep_alive=keep_alive,
            )

    transports.StdioTransport = CompatibleStdioTransport


def _patch_local_model_http_timeout() -> None:
    """Align only localhost chat-completion transport with runner timeout."""
    timeout_text = os.environ.get("LOCA_LOCAL_HTTP_TIMEOUT", "").strip()
    if not timeout_text:
        return
    try:
        timeout_seconds = float(timeout_text)
    except ValueError:
        return
    if timeout_seconds <= 0:
        return

    try:
        import requests
    except ImportError:
        return
    original = requests.post
    if getattr(original, "_loca_local_timeout_patch", False) is True:
        return

    def local_model_post(url, *args, **kwargs):
        parsed = urlsplit(str(url))
        if (
            parsed.hostname in {"127.0.0.1", "localhost"}
            and parsed.path.rstrip("/").endswith("/chat/completions")
        ):
            current = kwargs.get("timeout")
            if current is None or (
                isinstance(current, (int, float))
                and float(current) < timeout_seconds
            ):
                kwargs["timeout"] = timeout_seconds
        return original(url, *args, **kwargs)

    local_model_post._loca_local_timeout_patch = True
    local_model_post._loca_local_timeout_seconds = timeout_seconds
    requests.post = local_model_post


_patch_fastmcp_stdio_transport()
_patch_local_model_http_timeout()
