from __future__ import annotations

import argparse
import inspect
from pathlib import Path


def verify(loca_root: Path) -> None:
    source = loca_root / "gem" / "tools" / "mcp_tool.py"
    if not source.is_file():
        raise FileNotFoundError(f"missing LOCA MCP tool: {source}")

    # Importing the official module installs its StdioMCPServer hook. Creating
    # a transport is CPU-only and does not start the configured command.
    import gem.tools.mcp_tool  # noqa: F401
    from fastmcp.client.transports import StdioTransport
    from fastmcp.mcp_config import StdioMCPServer

    server = StdioMCPServer(command="printf", args=["ready"])
    transport = server.to_transport()
    if not isinstance(transport, StdioTransport):
        raise TypeError(f"unexpected transport type: {type(transport)!r}")
    if transport.command != "printf" or transport.args != ["ready"]:
        raise AssertionError("stdio transport changed command or args")
    print(
        "LOCA FastMCP compatibility: PASS "
        f"(log_file_supported={'log_file' in inspect.signature(StdioTransport).parameters})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loca-root", type=Path, required=True)
    args = parser.parse_args()
    verify(args.loca_root.resolve())


if __name__ == "__main__":
    main()
