"""Agent loop tests with a stand-in Groq client: no API key, no network."""
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest
from groq import APIStatusError, BadRequestError, NotFoundError, RateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import orchestrator


class FakeMCP:
    def __init__(self):
        self.calls = []

    async def discover_tools(self):
        return [{"name": "check_pto_balance", "description": "d", "input_schema": {"type": "object"}}]

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        return json.dumps({"available_days": 12})


def use_replies(monkeypatch, replies):
    """Make Groq(...).chat.completions.create return (or raise) each reply in turn."""
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=reply)])

    monkeypatch.setattr(orchestrator, "Groq", lambda **_: NS(chat=NS(completions=NS(create=create))))
    return requests


@pytest.mark.asyncio
async def test_tool_result_is_fed_back_before_final_answer(monkeypatch):
    call = NS(id="c1", function=NS(name="check_pto_balance", arguments='{"employee_id": "E1001"}'))
    requests = use_replies(monkeypatch, [NS(content=None, tool_calls=[call]), NS(content="You have 12 days.", tool_calls=None)])
    mcp = FakeMCP()
    result = await orchestrator.run_agent("PTO? I'm E1001", mcp=mcp)
    assert mcp.calls == [("check_pto_balance", {"employee_id": "E1001"})]
    assert result.final_answer == "You have 12 days."
    assert [s.tool_name for s in result.trace] == ["check_pto_balance"]
    assert requests[1]["messages"][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_retired_model_gives_clear_message(monkeypatch):
    response = httpx.Response(404, request=httpx.Request("POST", "https://api.groq.com"))
    use_replies(monkeypatch, [NotFoundError("model not found", response=response, body=None)])
    result = await orchestrator.run_agent("hello", mcp=FakeMCP())
    assert "no longer available" in result.final_answer
    assert result.escalated


def test_date_context_resolves_next_week():
    text = orchestrator._date_context(date(2026, 12, 23))  # a Wednesday
    assert "Today is Wednesday, 2026-12-23" in text
    assert "Monday 2026-12-28 to Friday 2027-01-01" in text
    assert "Thu 2026-12-31" in text
    assert "5 business days' notice: Wednesday 2026-12-30 or later" in text
    assert "15 business days' notice: Wednesday 2027-01-13 or later" in text


@pytest.mark.asyncio
async def test_date_is_sent_to_the_model(monkeypatch):
    requests = use_replies(monkeypatch, [NS(content="ok", tool_calls=None)])
    await orchestrator.run_agent("hello", mcp=FakeMCP())
    assert "Today is" in requests[0]["messages"][0]["content"]


def rate_limit(message):
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    return RateLimitError("rate limit", response=response, body={"error": {"message": message}})


@pytest.mark.asyncio
async def test_per_minute_limit_is_waited_out(monkeypatch):
    waits = []
    monkeypatch.setattr(orchestrator.time, "sleep", waits.append)
    use_replies(monkeypatch, [
        rate_limit("Limit 8000 on tokens per minute (TPM). Please try again in 7.185s."),
        NS(content="ok", tool_calls=None),
    ])
    result = await orchestrator.run_agent("hello", mcp=FakeMCP())
    assert result.final_answer == "ok" and not result.rate_limited
    assert waits == [pytest.approx(7.685)]


@pytest.mark.asyncio
async def test_daily_limit_is_reported_not_retried(monkeypatch):
    use_replies(monkeypatch, [rate_limit("Limit 200000 on tokens per day (TPD). Please try again in 12m3.5s.")])
    result = await orchestrator.run_agent("hello", mcp=FakeMCP())
    assert result.rate_limited and "daily" in result.final_answer


@pytest.mark.asyncio
async def test_last_round_forces_an_answer(monkeypatch):
    call = NS(id="c", function=NS(name="check_pto_balance", arguments="{}"))
    replies = [NS(content=None, tool_calls=[call]) for _ in range(orchestrator.MAX_TOOL_ITERATIONS - 1)]
    requests = use_replies(monkeypatch, replies + [NS(content="Not covered by the policies.", tool_calls=None)])
    result = await orchestrator.run_agent("parental leave in the US?", mcp=FakeMCP())
    assert result.final_answer == "Not covered by the policies."
    assert all(r["tool_choice"] == "auto" for r in requests[:-1])
    # Without tools in the request the model cannot call one; what was found is passed as text.
    assert "tools" not in requests[-1] and not any(m.get("tool_calls") for m in requests[-1]["messages"])
    assert '"available_days": 12' in requests[-1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_repeated_malformed_tool_calls_still_get_an_answer(monkeypatch):
    monkeypatch.setattr(orchestrator.time, "sleep", lambda s: None)
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
    malformed = BadRequestError("bad", response=response, body={"error": {"code": "tool_use_failed"}})
    call = NS(id="c", function=NS(name="check_pto_balance", arguments="{}"))
    use_replies(monkeypatch, [NS(content=None, tool_calls=[call])] + [malformed] * orchestrator.MAX_GROQ_RETRIES
                + [NS(content="You have 12 days.", tool_calls=None)])
    result = await orchestrator.run_agent("PTO?", mcp=FakeMCP())
    assert result.final_answer == "You have 12 days."


def too_large():
    response = httpx.Response(413, request=httpx.Request("POST", "https://api.groq.com"))
    return APIStatusError("Request too large: Limit 8000, Requested 8010", response=response, body={"error": {}})


class SearchMCP(FakeMCP):
    """Returns the same passages for every search, as similar searches do in practice."""

    async def call_tool(self, name, arguments):
        return json.dumps({"results": [{"doc_id": f"POL-00{i}", "doc_title": "t", "section_heading": "1. Scope",
                                        "snippet": "x" * 500, "score": 0.5, "source_path": "p"} for i in range(5)]}, indent=2)


@pytest.mark.asyncio
async def test_too_large_request_is_shrunk_and_answered(monkeypatch):
    call = NS(id="c", function=NS(name="search_policy_documents", arguments='{"query": "parental leave"}'))
    search = NS(content=None, tool_calls=[call])
    requests = use_replies(monkeypatch, [search, search, search, too_large(), NS(content="Not covered.", tool_calls=None)])
    result = await orchestrator.run_agent("parental leave in the US?", mcp=SearchMCP())
    assert result.final_answer == "Not covered." and not result.escalated
    assert requests[-1]["messages"][-1]["content"].count("x" * 500) == 5  # 15 passages, 5 of them different


@pytest.mark.asyncio
async def test_request_that_stays_too_large_gets_a_clear_message(monkeypatch):
    use_replies(monkeypatch, [too_large(), too_large(), too_large()])
    result = await orchestrator.run_agent("everything about everything", mcp=SearchMCP())
    assert "one topic at a time" in result.final_answer and result.escalated


@pytest.mark.asyncio
async def test_invented_policy_is_sent_back_once(monkeypatch):
    call = NS(id="c", function=NS(name="search_policy_documents", arguments='{"query": "conduct"}'))
    invented = "See POL\u2011018\u202fSec.\u202f4."  # typographic characters, as gpt-oss writes them
    requests = use_replies(monkeypatch, [NS(content=invented, tool_calls=None), NS(content=None, tool_calls=[call]),
                                         NS(content="See POL-003 Sec. 1.", tool_calls=None)])
    result = await orchestrator.run_agent("someone behaves badly", mcp=SearchMCP())
    assert result.final_answer == "See POL-003 Sec. 1."
    assert any("POL-018 was not found" in (m["content"] or "") for m in requests[1]["messages"] if m["role"] == "system")


@pytest.mark.asyncio
async def test_error_that_stays_is_shown_to_the_reader(monkeypatch):
    use_replies(monkeypatch, [NS(content="See POL-018.", tool_calls=None)] * 2)
    result = await orchestrator.run_agent("hello", mcp=FakeMCP())
    assert result.final_answer.startswith("See POL-018.") and "Please check before relying on this" in result.final_answer


def test_weekday_must_match_the_date():
    assert orchestrator._find_problems("Start on **Monday\u202f2026\u201112\u201131**, equipment by Wednesday 2026-12-30.", []) \
        == ["2026-12-31 is a Thursday, not a Monday"]
    assert orchestrator._find_problems("Mon 2026-12-28 to Fri 2027-01-01, not Monday 2026-13-45", []) == []


def test_policies_named_earlier_in_the_conversation_may_be_cited():
    history = [{"role": "assistant", "content": "POL-002 Sec. 3 allows 20 days."}, {"role": "tool", "content": '{"doc_id": "POL-001"}'}]
    assert orchestrator._find_problems("As POL-002 and POL-001 say", history) == []
