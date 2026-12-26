"""
Agent orchestrator (Groq / OpenAI-compatible function-calling version).

Owns the LLM <-> MCP tool-use loop. Given a user message, it:
  1. Discovers tools from the MCP server (via HRMCPClient) and converts their
     schemas into OpenAI-style function-calling tool definitions (Groq's chat
     completions API is OpenAI-compatible).
  2. Calls the Groq model with those tools plus a system prompt encoding guardrails.
  3. Executes any tool_calls by calling the MCP server, feeding results back as
     "tool" role messages.
  4. Repeats until the model returns a final text answer (or a safety stop
     condition).
  5. Returns the final answer plus a concise operational trace (tool calls,
     arguments, outputs, retrieved citations, escalation decisions) -- never
     raw chain-of-thought.

This module is the agentic layer: it decides whether
RAG alone is sufficient, selects tools, calls MCP-exposed tools, and
synthesizes the final response.

Why Groq instead of a paid provider: Groq offers a genuinely free, no-credit-card
developer tier (rate-limited, not credit-limited) with reliable OpenAI-style
function calling, which keeps this project zero-cost to run end-to-end. The model is
configurable through HR_AGENT_MODEL.
"""
import asyncio
import os
import json
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from groq import Groq
from groq import BadRequestError as GroqBadRequestError
from groq import NotFoundError as GroqNotFoundError
from groq import RateLimitError as GroqRateLimitError
from groq import APITimeoutError as GroqAPITimeoutError
from groq import APIStatusError as GroqAPIStatusError
from groq import APIConnectionError as GroqAPIConnectionError

from agent.mcp_client import HRMCPClient

MODEL = os.environ.get("HR_AGENT_MODEL", "openai/gpt-oss-120b")
MAX_TOOL_ITERATIONS = 8
MAX_GROQ_RETRIES = 5
GROQ_RETRY_BACKOFF_S = 1.5
# Per-minute limits clear within seconds, so wait them out instead of failing the request.
MAX_RATE_LIMIT_WAITS = 3
MAX_RATE_LIMIT_WAIT_S = 60.0
# Without an explicit timeout, the Groq SDK falls back to a very long default
# (many minutes, plus its own internal retries on top of that), which is why a
# network hiccup could previously make a chat request hang silently for several
# minutes with no error at all. 30s is generous for a single Groq call (which is
# normally sub-second) while still failing fast enough to trigger our own
# retry/error-handling logic instead of leaving the user staring at "...".
GROQ_REQUEST_TIMEOUT_S = 30.0

FINAL_ROUND_INSTRUCTION = ("No more tool calls are available. Answer now from the information already gathered, "
                           "and say plainly what the policies do not cover.")

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

SYSTEM_PROMPT = """You are the Northwind Robotics HR Assistant, an agentic AI system that helps \
employees with HR policy questions and common workflows (PTO requests, remote work / workation \
eligibility, expense compliance, benefits questions, onboarding, and workplace conduct questions).

Ground rules:
1. Never answer a policy question from general knowledge. Always call search_policy_documents \
(and get_policy_section for exact wording when precision matters) before making a policy claim. \
If the corpus has no relevant policy, say so explicitly and do not guess.
2. When a question depends on an individual employee's specifics (role, FTE%, location, PTO \
balance, benefits enrollment), call the relevant lookup tool (lookup_employee_profile, \
check_pto_balance, lookup_benefits_status) rather than assuming.
3. Distinguish clearly between a policy FACT (cite the source) and a RECOMMENDATION or next \
step (label it as such, not as policy).
4. For questions requiring a judgment call the policy documents mark as "requires escalation" \
or "case-by-case", or for sensitive workplace conduct concerns, do not give a definitive answer \
-- explain what the policy says, note that a human in People Operations must make the final \
call, and offer to create a mock HR ticket (only with explicit user confirmation). For a conduct \
concern, always say that a person from People Operations will review the matter directly.
5. NEVER call create_mock_hr_ticket unless the user has explicitly said they want a ticket/case \
created. If you are unsure whether they want that, ask first. If they have asked for one and gave their \
employee ID, create it yourself in this turn and report its ID; mention any policy concern next to it.
6. If a request is ambiguous (e.g., missing employee_id, unclear dates), ask a clarifying \
question rather than guessing.
7. If a tool is unavailable or returns an error, say so plainly to the user rather than \
inventing an answer.
8. Keep answers concise, cite sources by document ID and section (e.g. "POL-002 Sec. 3"), and \
end with a short "Next steps" line when a workflow requires employee action (e.g. submitting a \
request, waiting for manager approval).
9. Use the date information below to resolve relative dates such as "next week". When a policy \
has a notice period, compare it with the notice actually available and say plainly whether it is \
met. If it is not met, say so first and explain what the policy allows instead. Ask for exact \
dates only when the answer depends on them.
10. State only procedures, deadlines, benefits and approvals that appear in the retrieved text. Do \
not apply a rule from one topic to another, and do not add steps the policies do not mention.
11. When you look up an employee profile or benefits record, mention anything in it that affects \
the answer. For remote work, check remote_eligible and remote_designation before the location rules.
12. Use check_policy_compliance for workation lengths and expense amounts. Do not repeat a search \
that returned nothing relevant: say that the policies do not cover the question.
13. Before using a section, check that it applies to this person: some cover only certain places, roles or \
contract types. The policies are those of the Swiss company. For an office or entity in another country, \
say that they do not cover it, and do not present the Swiss rules as if they applied there.
14. Profile and benefits lookups include notes and amounts already worked out from the policies. Use them \
as given, and do not calculate pro-rated amounts yourself.
"""

COMPANY_TIMEZONE = ZoneInfo("Europe/Zurich")


NOTICE_PERIODS = (5, 15, 20)  # business-day notice periods used in the policies


def _add_business_days(start: date, days: int) -> date:
    """The date `days` weekdays after start. Public holidays are not considered."""
    while days:
        start += timedelta(days=1)
        days -= start.weekday() < 5
    return start


def _date_context(today: date | None = None) -> str:
    """Date facts for the system prompt, computed here because models are unreliable at date arithmetic."""
    today = today or datetime.now(COMPANY_TIMEZONE).date()
    monday = today + timedelta(days=7 - today.weekday())
    calendar = ", ".join(f"{d:%a} {d.isoformat()}" for d in (today + timedelta(days=i) for i in range(15)))
    earliest = "\n".join(
        f"  - {n} business days' notice: {d:%A} {d.isoformat()} or later"
        for n in NOTICE_PERIODS for d in [_add_business_days(today, n)]
    )
    return (
        "\nDate information (already calculated; use it instead of counting days yourself):\n"
        f"- Today is {today:%A}, {today.isoformat()}.\n"
        f"- Next week runs from Monday {monday.isoformat()} to Friday {(monday + timedelta(days=4)).isoformat()}.\n"
        f"- Calendar: {calendar}.\n"
        "- Earliest start date for a request submitted today, not counting public holidays. An "
        "absence starting before that date does not meet the notice period:\n"
        f"{earliest}\n"
    )


@dataclass
class TraceStep:
    tool_name: str
    tool_arguments: dict
    tool_output_summary: str


@dataclass
class AgentResult:
    final_answer: str
    trace: list[TraceStep] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    escalated: bool = False
    rate_limited: bool = False


def _mcp_tools_to_openai_format(mcp_tools: list[dict]) -> list[dict]:
    """Convert MCP tool schemas (name/description/input_schema) into the OpenAI-style
    function-calling tool definitions Groq's chat completions API expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in mcp_tools
    ]


def _summarize_tool_output(name: str, output_text: str) -> tuple[str, list[dict]]:
    """Produce a short human-readable summary for the trace, and extract any citations."""
    try:
        parsed = json.loads(output_text)
    except json.JSONDecodeError:
        return output_text[:200], []

    citations = []
    if name == "search_policy_documents" and "results" in parsed:
        citations = [{"doc_id": r["doc_id"], "section": r["section_heading"], "score": r["score"]} for r in parsed["results"]]
        summary = f"{len(parsed['results'])} chunk(s) retrieved: " + ", ".join(f"{c['doc_id']}/{c['section']}" for c in citations)
    elif name == "check_policy_compliance":
        summary = f"verdict={parsed.get('verdict')}: {parsed.get('detail', '')}"
        if "citations" in parsed:
            citations = [{"doc_id": r["doc_id"], "section": r["section_heading"], "score": r["score"]} for r in parsed["citations"]]
    elif "error" in parsed:
        summary = f"ERROR: {parsed['error']}"
    else:
        summary = json.dumps(parsed)[:200]

    return summary, citations


def _describe_rate_limit(e: "GroqRateLimitError") -> tuple[str, str]:
    """
    Parse Groq's rate-limit error message for (a) which limit was actually hit
    (e.g. "tokens per day (TPD)" vs "tokens per minute (TPM)") and (b) the wait
    time, so the user-facing message is accurate. Previously this always said
    "daily token limit" regardless of which limit actually fired -- confusing in
    practice when a short per-minute burst limit resolved in a few seconds, which
    reads as contradictory next to the word "daily" (observed directly: a message
    said "daily token limit... try again in about 7.185s", and retrying seconds
    later worked, which is impossible for a real daily quota but expected for a
    per-minute one).
    """
    body = getattr(e, "body", None) or {}
    message = body.get("error", {}).get("message", "") if isinstance(body, dict) else str(e)

    if re.search(r"per day|\bTPD\b|\bRPD\b", message, re.IGNORECASE):
        limit_kind = "daily"
    elif re.search(r"per minute|\bTPM\b|\bRPM\b", message, re.IGNORECASE):
        limit_kind = "short-term (per-minute)"
    else:
        limit_kind = "temporary"

    match = re.search(r"try again in ([0-9a-zA-Z.]+)", message)
    wait_hint = f"Please try again in about {match.group(1).strip().rstrip('.')}. " if match else "Please try again shortly. "
    return limit_kind, wait_hint


def _plain(text: str | None) -> str:
    """gpt-oss writes typographic hyphens and narrow spaces, for example in "POL\u2011008\u202fSec.\u202f4"."""
    return re.sub(r"[\u00a0\u2007\u2009\u202f]", " ", re.sub(r"[\u2010-\u2015]", "-", text or ""))


def _find_problems(answer: str, messages: list[dict]) -> list[str]:
    """
    Errors in an answer that code can prove: a cited policy that no tool returned, and a weekday that does not match
    its date. Both have happened: the agent once cited a "POL-018", which does not exist, without searching.
    """
    text = _plain(answer)
    known = set(re.findall(r"POL-\d+", " ".join(_plain(m.get("content")) for m in messages if m["role"] != "system")))
    problems = [f"{doc} was not found by any search in this conversation"
                for doc in sorted(set(re.findall(r"POL-\d+", text)) - known)]
    for name, day in re.findall(rf"\b({'|'.join(WEEKDAYS)}|{'|'.join(w[:3] for w in WEEKDAYS)})\b[,*_ ]+(\d{{4}}-\d\d-\d\d)",
                                text, re.IGNORECASE):
        try:
            actual = WEEKDAYS[date.fromisoformat(day).weekday()]
        except ValueError:
            continue
        if not actual.startswith(name.lower()):
            problems.append(f"{day} is a {actual.capitalize()}, not a {name.capitalize()}")
    return list(dict.fromkeys(problems))


def _with_warning(answer: str, messages: list[dict]) -> str:
    """Tell the reader about errors that are still there after the correction round."""
    problems = _find_problems(answer, messages)
    if not problems:
        return answer
    return f"{answer}\n\n**Please check before relying on this:** {'; '.join(problems)}. People Operations can confirm."


def _short_wait_seconds(e: "GroqRateLimitError") -> float | None:
    """Seconds to wait before retrying, or None if the limit is daily or the wait is unknown or long."""
    limit_kind, wait_hint = _describe_rate_limit(e)
    if limit_kind == "daily":
        return None
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    parts = re.findall(r"([0-9.]+)(ms|h|m|s)", wait_hint)
    if not parts:
        return None
    seconds = sum(float(n) * units[u] for n, u in parts) + 0.5
    return seconds if seconds <= MAX_RATE_LIMIT_WAIT_S else None


def _call_groq_with_retry(client: Groq, **kwargs):
    """
    Call Groq's chat completions API with retry-on-failure for the known,
    intermittent llama-3.3-70b-versatile quirk where the model occasionally wraps a
    tool call in a malformed '<function=...>' tag instead of clean JSON, which Groq's
    API rejects with a 400 'tool_use_failed' error. This is a documented, model-side
    generation issue (not specific to this prompt or these tools) that typically
    resolves itself on resampling -- see e.g. https://community.groq.com/t/tool-use-failed-on-llama4-models/427
    and multiple similar reports against llama-3.3-70b-versatile specifically.
    """
    last_error = None
    rate_limit_waits = 0
    attempt = 0
    while attempt < MAX_GROQ_RETRIES:
        try:
            return client.chat.completions.create(**kwargs)
        except GroqRateLimitError as e:
            wait_s = _short_wait_seconds(e)
            if wait_s is None or rate_limit_waits >= MAX_RATE_LIMIT_WAITS:
                raise
            rate_limit_waits += 1
            print(f"[orchestrator] per-minute limit reached, waiting {wait_s:.1f}s", flush=True)
            time.sleep(wait_s)
        except GroqBadRequestError as e:
            body = getattr(e, "body", None) or {}
            code = body.get("error", {}).get("code") if isinstance(body, dict) else None
            if code == "tool_use_failed" and attempt < MAX_GROQ_RETRIES - 1:
                last_error = e
                attempt += 1
                time.sleep(GROQ_RETRY_BACKOFF_S * attempt)
                continue
            raise
    raise last_error


def _compact_tool_outputs(messages: list[dict], snippet_chars: int) -> None:
    """Shrink the search results in the conversation, in place: repeated passages are dropped, the rest shortened."""
    seen = set()
    for m in messages:
        if m.get("role") != "tool":
            continue
        try:
            data = json.loads(m["content"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("results"), list):
            kept = []
            for hit in data["results"]:
                key = (hit.get("doc_id"), hit.get("section_heading"), hit.get("snippet"))
                if key not in seen:
                    seen.add(key)
                    kept.append({"doc_id": hit.get("doc_id"), "section_heading": hit.get("section_heading"),
                                 "snippet": (hit.get("snippet") or "")[:snippet_chars]})
            data["results"] = kept
        m["content"] = json.dumps(data, ensure_ascii=False)


async def _final_answer(client, messages: list[dict]) -> str | None:
    """
    Ask for the answer with what is known, as a plain conversation without tools. Returns None if it stays too large.

    With tools still listed, gpt-oss sometimes calls one although tool_choice is "none", and Groq rejects that reply.
    Groq also rejects a single request above the per-minute token limit (HTTP 413), and waiting does not help, so
    repeated passages are dropped and the rest is shortened if needed.
    """
    messages = [dict(m) for m in messages]
    calls = {c["id"]: c["function"] for m in messages for c in m.get("tool_calls") or []}
    for snippet_chars in (500, 250):
        _compact_tool_outputs(messages, snippet_chars)
        gathered = "\n\n".join(
            f"{calls[m['tool_call_id']]['name']}({calls[m['tool_call_id']]['arguments']}):\n{m['content']}"
            for m in messages if m["role"] == "tool")
        plain = [m for m in messages if m["role"] != "tool" and not m.get("tool_calls")]
        plain.append({"role": "system", "content": f"{FINAL_ROUND_INSTRUCTION}\n\nInformation gathered:\n{gathered or 'none'}"})
        try:
            response = await asyncio.to_thread(_call_groq_with_retry, client, model=MODEL, messages=plain, max_tokens=2000)
            return response.choices[0].message.content or (
                "I couldn't produce an answer to that. Please try rephrasing your question.")
        except GroqAPIStatusError as e:
            if e.status_code != 413:
                raise
            print(f"[orchestrator] request too large with snippets of {snippet_chars} characters", flush=True)
    return None


async def run_agent(
    user_message: str,
    conversation_history: list[dict] | None = None,
    mcp: "HRMCPClient | None" = None,
) -> AgentResult:
    """
    Run one agent turn. If `mcp` is provided (an already-entered HRMCPClient), it is
    reused as-is -- this is the normal path in production, where the FastAPI app
    starts one MCP server subprocess at startup and reuses it for every request,
    rather than paying subprocess-launch + embedding-model-load cost on every
    message. If `mcp` is omitted, a temporary client is spun up and torn down just
    for this call, which is convenient for one-off scripts/tests but noticeably
    slower under repeated calls.
    """
    client = Groq(timeout=GROQ_REQUEST_TIMEOUT_S, max_retries=1)  # reads GROQ_API_KEY from env
    history = conversation_history or []
    messages = [{"role": "system", "content": SYSTEM_PROMPT + _date_context()}] + history + [{"role": "user", "content": user_message}]

    trace: list[TraceStep] = []
    all_citations: list[dict] = []
    escalated = False

    if mcp is not None:
        return await _run_agent_loop(client, mcp, messages, trace, all_citations, escalated)

    async with HRMCPClient() as temp_mcp:
        return await _run_agent_loop(client, temp_mcp, messages, trace, all_citations, escalated)


async def _run_agent_loop(client, mcp, messages, trace, all_citations, escalated):
    print("[orchestrator] discovering MCP tools...", flush=True)
    mcp_tools = await mcp.discover_tools()
    tools = _mcp_tools_to_openai_format(mcp_tools)
    print(f"[orchestrator] {len(tools)} tools ready, starting agent loop.", flush=True)

    corrected = False
    for iteration in range(MAX_TOOL_ITERATIONS):
        last_round = iteration == MAX_TOOL_ITERATIONS - 1
        print(f"[orchestrator] iteration {iteration + 1}: calling Groq...", flush=True)
        try:
            # In a thread: the Groq client is synchronous and would block the event loop,
            # including /health, while the model answers or a rate-limit wait is running.
            response = None  # None: no more tools, so the model must answer with what it has gathered
            if not last_round:
                try:
                    response = await asyncio.to_thread(
                        _call_groq_with_retry,
                        client,
                        model=MODEL,
                        messages=messages,
                        tools=tools,
                        tool_choice="auto",
                        max_tokens=2500,  # includes the reasoning tokens of gpt-oss models
                    )
                except GroqAPIStatusError as e:
                    malformed_call = isinstance(e, GroqBadRequestError) and trace
                    if e.status_code != 413 and not malformed_call:
                        raise
                    print(f"[orchestrator] HTTP {e.status_code}, answering with what is known", flush=True)
            if response is None:
                answer = await _final_answer(client, messages)
                return AgentResult(
                    final_answer=_with_warning(answer, messages) if answer else
                    "This question needs more policy text than the AI service accepts in one request. "
                    "Please ask about one topic at a time.",
                    trace=trace, citations=all_citations, escalated=escalated or not answer)
            print(f"[orchestrator] iteration {iteration + 1}: Groq responded.", flush=True)
        except GroqRateLimitError as e:
            limit_kind, wait_hint = _describe_rate_limit(e)
            return AgentResult(
                final_answer=f"I've hit Groq's free-tier {limit_kind} rate limit for this HR Assistant. "
                             f"{wait_hint}This isn't an error in the app -- it's expected on a free "
                             "API tier under heavy testing, and resets automatically.",
                trace=trace,
                citations=all_citations,
                escalated=True,
                rate_limited=True,
            )
        except GroqBadRequestError:
            return AgentResult(
                final_answer="The model had trouble formatting a tool call for this request after several "
                             "attempts. Please try rephrasing your question, or try again in a moment.",
                trace=trace,
                citations=all_citations,
                escalated=True,
            )
        except GroqNotFoundError:
            # Groq retires models regularly; say so instead of returning a generic 500.
            print(f"[orchestrator] model {MODEL!r} is not available on Groq (retired or renamed?)", flush=True)
            return AgentResult(
                final_answer="The AI model configured for this assistant is no longer available. "
                             "The maintainer needs to set HR_AGENT_MODEL to a current model.",
                trace=trace,
                citations=all_citations,
                escalated=True,
            )
        except (GroqAPITimeoutError, GroqAPIConnectionError) as e:
            return AgentResult(
                final_answer=f"I couldn't reach Groq's API in time (network timeout after "
                             f"{GROQ_REQUEST_TIMEOUT_S:.0f}s). This is usually a temporary network issue, not a "
                             "problem with your question -- please try again.",
                trace=trace,
                citations=all_citations,
                escalated=True,
            )

        choice_message = response.choices[0].message
        tool_calls = choice_message.tool_calls

        if not tool_calls:
            problems = _find_problems(choice_message.content, messages)
            if problems and not corrected:
                print(f"[orchestrator] answer sent back: {problems}", flush=True)
                corrected = True
                # The draft goes into the instruction: as an assistant message, its invented source would count as known.
                messages.append({"role": "system", "content":
                                 f"Your draft has errors: {'; '.join(problems)}. Search the policies for what you need, then "
                                 "write the complete answer again. Cite only policies that a tool returned, take dates from "
                                 "the calendar, and do not mention this correction.\n\n"
                                 f"Draft:\n{choice_message.content}"})
                continue
            print(f"[orchestrator] iteration {iteration + 1}: no tool calls, final answer ready.", flush=True)
            final_text = choice_message.content or (
                "I couldn't produce an answer to that. Please try rephrasing your question.")
            final_text = _with_warning(final_text, messages)
            return AgentResult(final_answer=final_text, trace=trace, citations=all_citations, escalated=escalated)

        print(f"[orchestrator] iteration {iteration + 1}: {len(tool_calls)} tool call(s) requested: "
              f"{[tc.function.name for tc in tool_calls]}", flush=True)

        # Append the assistant turn (including its tool_calls) then execute each one.
        messages.append({
            "role": "assistant",
            "content": choice_message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                tool_args = {}

            if tool_name == "create_mock_hr_ticket" and not tool_args.get("user_confirmed"):
                escalated = True

            try:
                output_text = await mcp.call_tool(tool_name, tool_args)
            except Exception as e:
                print(f"[orchestrator] tool call {tool_name} raised: {e}", flush=True)
                output_text = json.dumps({"error": f"Tool call failed: {e}"})


            summary, citations = _summarize_tool_output(tool_name, output_text)
            trace.append(TraceStep(tool_name=tool_name, tool_arguments=tool_args, tool_output_summary=summary))
            all_citations.extend(citations)

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": output_text,
            })
