"""
MCP client wrapper used by the agent orchestrator.

Launches mcp_server/server.py as a subprocess over stdio (per the MCP spec) and
exposes async discover_tools() / call_tool() methods. This is intentionally a
real MCP client -- the orchestrator never calls mock_data or rag functions
directly; every access goes through this client and the MCP server process.

Every call is wrapped in asyncio.wait_for() with an explicit timeout. Without
this, a stalled stdio pipe (e.g. a subprocess-communication hang, which can
happen on Windows) would hang indefinitely with no error and no log output --
which is exactly the "stuck on the thinking dots with zero terminal output"
symptom this project hit in practice. A timeout turns that into a clear,
catchable error instead.
"""
import os
import sys
import time
import asyncio
from pathlib import Path
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "mcp_server" / "server.py"

MCP_CALL_TIMEOUT_S = 45.0
# Separate, more generous timeout for the one-time startup handshake, since it has to
# wait for the subprocess's RAG-stack warmup (embedding model + vector index load) to
# finish first -- which can legitimately take much longer than a normal tool call,
# especially on a slow first import (e.g. antivirus-scanned torch DLLs on Windows).
#MCP_STARTUP_TIMEOUT_S = 120.0
MCP_STARTUP_TIMEOUT_S = 600.0

class MCPTimeoutError(RuntimeError):
    """Raised when an MCP call (discovery or tool execution) doesn't complete
    within MCP_CALL_TIMEOUT_S -- almost always means the subprocess pipe stalled."""


class HRMCPClient:
    def __init__(self):
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self):
        print("[mcp_client] launching MCP server subprocess...", flush=True)
        t0 = time.perf_counter()
        self._stack = AsyncExitStack()
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(SERVER_SCRIPT)],
            env=os.environ.copy(),
        )
        read_stream, write_stream = await self._stack.enter_async_context(stdio_client(server_params))
        self.session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        # This handshake can only complete after the subprocess finishes its RAG-stack
        # warmup (see mcp_server/server.py) and enters its protocol loop, so timing it
        # from here indirectly measures warmup duration -- reliably, from the parent
        # process's own stdout, regardless of how the subprocess's stderr is routed on
        # a given platform/terminal (which turned out to be uncertain enough on Windows
        # not to depend on for diagnostics).
        await asyncio.wait_for(self.session.initialize(), timeout=MCP_STARTUP_TIMEOUT_S)
        elapsed = time.perf_counter() - t0
        print(f"[mcp_client] MCP session initialized in {elapsed:.1f}s.", flush=True)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self._stack.aclose()

    async def discover_tools(self) -> list[dict]:
        """Return tool schemas in OpenAI-style function-calling format (Groq is OpenAI-compatible)."""
        print("[mcp_client] discover_tools: calling session.list_tools()...", flush=True)
        try:
            resp = await asyncio.wait_for(self.session.list_tools(), timeout=MCP_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"MCP list_tools() did not respond within {MCP_CALL_TIMEOUT_S:.0f}s -- the MCP "
                "server subprocess is likely stalled or its stdio pipe is stuck."
            )
        print(f"[mcp_client] discover_tools: got {len(resp.tools)} tools.", flush=True)
        tools = []
        for t in resp.tools:
            tools.append({
                "name": t.name,
                "description": t.description,
                "input_schema": t.inputSchema,
            })
        return tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        print(f"[mcp_client] call_tool: {name}({arguments})...", flush=True)
        try:
            result = await asyncio.wait_for(self.session.call_tool(name, arguments), timeout=MCP_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"MCP tool call '{name}' did not respond within {MCP_CALL_TIMEOUT_S:.0f}s -- the MCP "
                "server subprocess is likely stalled or its stdio pipe is stuck."
            )
        print(f"[mcp_client] call_tool: {name} returned.", flush=True)
        # MCP tool results are a list of content blocks; our server always returns one TextContent.
        text_parts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(text_parts)
