"""
MCP smoke test (required by project rubric section 8: "at least one test or script
that verifies MCP tool discovery or a simple MCP tool call").

This spins up the real MCP server as a subprocess and talks to it over the actual
stdio transport -- not a mock -- to prove the agent's tool-calling path is real.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.mcp_client import HRMCPClient

EXPECTED_TOOLS = {
    "search_policy_documents",
    "get_policy_section",
    "lookup_employee_profile",
    "check_pto_balance",
    "lookup_benefits_status",
    "create_mock_hr_ticket",
    "check_policy_compliance",
}


@pytest.mark.asyncio
async def test_mcp_tool_discovery():
    async with HRMCPClient() as mcp:
        tools = await mcp.discover_tools()
        tool_names = {t["name"] for t in tools}
        assert EXPECTED_TOOLS.issubset(tool_names), f"Missing tools: {EXPECTED_TOOLS - tool_names}"
        assert len(tools) >= 5, "Rubric requires at least 5 MCP-exposed tools"


@pytest.mark.asyncio
async def test_mcp_call_structured_data_tool():
    async with HRMCPClient() as mcp:
        result = await mcp.call_tool("lookup_employee_profile", {"employee_id": "E1001"})
        assert "Lena Fischer" in result


@pytest.mark.asyncio
async def test_mcp_call_unknown_employee_returns_error_not_crash():
    async with HRMCPClient() as mcp:
        result = await mcp.call_tool("lookup_employee_profile", {"employee_id": "E9999"})
        assert "error" in result
