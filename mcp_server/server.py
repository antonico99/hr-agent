"""
HR Agent MCP Server.

Exposes 7 tools to any MCP-compatible client (our agent orchestrator uses this
over stdio; it could equally be run as a localhost HTTP/Streamable-HTTP service).

Tools:
  1. search_policy_documents  - RAG semantic search over the policy corpus
  2. get_policy_section       - fetch a specific policy section verbatim (for citation)
  3. lookup_employee_profile  - mock structured data: employee record
  4. check_pto_balance        - mock structured data: PTO balance
  5. lookup_benefits_status   - mock structured data: benefits enrollment
  6. create_mock_hr_ticket    - mock action (write), requires explicit confirmation upstream
  7. check_policy_compliance  - composite tool: RAG + rule check for common compliance questions

Run standalone for manual testing:  python -m mcp_server.server
"""
import json
import sys
import asyncio
from pathlib import Path
from datetime import datetime, timedelta, timezone

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.retrieve import (
    search_policy_documents as rag_search,
    get_policy_section as rag_get_section,
    RagUnavailableError,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "mock_data"

app = Server("hr-agent-mcp")


def _load(name: str) -> dict:
    with open(DATA_DIR / name) as f:
        return json.load(f)


def _find_employee(employee_id: str) -> dict | None:
    data = _load("employees.json")
    return next((e for e in data["employees"] if e["employee_id"] == employee_id), None)


def _find_pto(employee_id: str) -> dict | None:
    data = _load("pto_balances.json")
    return next((p for p in data["pto_balances"] if p["employee_id"] == employee_id), None)


def _find_benefits(employee_id: str) -> dict | None:
    data = _load("benefits_status.json")
    return next((b for b in data["benefits_status"] if b["employee_id"] == employee_id), None)


WELLNESS_STIPEND_CHF = 600


def _entitlements(emp: dict) -> dict:
    """Benefits eligibility from the table in POL-003 Sec. 1, worked out here so the model does not have to."""
    kind, fte = emp["employment_type"], emp["fte_percent"]
    if kind == "fixed_term_contract":
        start, end = (datetime.fromisoformat(emp[k]) for k in ("start_date", "contract_end_date"))
        # The day after the end date closes the last month: 1 July to 31 December is 6 months.
        end += timedelta(days=1)
        months = (end.year - start.year) * 12 + end.month - start.month - (end.day < start.day)
        health, pension, wellness = months >= 6, months >= 6 and fte >= 60, 0
    else:
        health, pension = fte >= 40, fte >= 60
        wellness = round(WELLNESS_STIPEND_CHF * fte / 100) if fte >= 60 else 0
    return {
        "source": "POL-003 Sec. 1 and 4",
        "note": "Eligible does not mean enrolled. Call lookup_benefits_status for the enrollment before answering.",
        "health_supplement_eligible": health,
        "pension_topup_eligible": pension,
        "wellness_stipend_eligible": wellness > 0,
        "wellness_stipend_annual_chf": wellness,
    }


def _remote_work_note(emp: dict) -> str:
    if emp["remote_eligible"]:
        return "Remote-eligible: POL-002 Sec. 1-3 apply."
    return ("On-site role, not remote-eligible: an ongoing or multi-week remote stay is not available under POL-002 Sec. 1-3, "
            "in any canton or country. The 4 weeks in another canton (Sec. 2) do not apply either. Exceptions: single days at manager discretion (Sec. 11), or a temporary "
            "arrangement for documented medical or caregiving reasons (Sec. 10).")


# Sent with every policy text, because the texts themselves do not say that they are for Switzerland only.
POLICY_SCOPE = ("These policies cover employees of the Swiss company, Northwind Robotics AG. They do not cover offices or entities "
                "in other countries: for those, say that no policy is available and do not quote the Swiss rules.")

TOOLS = [
    Tool(
        name="search_policy_documents",
        description="Semantic search over the HR policy corpus. Returns top-k relevant chunks with doc_id, "
                     "title, section heading, and snippet for citation. Use this whenever a question requires "
                     "grounding in company policy.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query"},
                "top_k": {"type": "integer", "description": "Number of chunks to retrieve", "default": 5},
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="get_policy_section",
        description="Retrieve the full verbatim text of one specific policy section, given a doc_id (e.g. "
                     "'POL-001') and section_heading exactly as returned by search_policy_documents. Use this to "
                     "confirm exact wording before citing a specific clause.",
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "section_heading": {"type": "string"},
            },
            "required": ["doc_id", "section_heading"],
        },
    ),
    Tool(
        name="lookup_employee_profile",
        description="Look up a mock employee record (role, department, employment type, FTE%, office location, "
                     "country of employment, remote-work designation, manager) by employee_id.",
        inputSchema={
            "type": "object",
            "properties": {"employee_id": {"type": "string"}},
            "required": ["employee_id"],
        },
    ),
    Tool(
        name="check_pto_balance",
        description="Look up a mock employee's current PTO balance, YTD accrual/usage, carryover, and any "
                     "pending PTO requests, by employee_id.",
        inputSchema={
            "type": "object",
            "properties": {"employee_id": {"type": "string"}},
            "required": ["employee_id"],
        },
    ),
    Tool(
        name="lookup_benefits_status",
        description="Look up a mock employee's benefits enrollment status: health supplement, pension top-up, "
                     "wellness stipend usage, parental leave usage, by employee_id.",
        inputSchema={
            "type": "object",
            "properties": {"employee_id": {"type": "string"}},
            "required": ["employee_id"],
        },
    ),
    Tool(
        name="create_mock_hr_ticket",
        description="Create a MOCK HR case ticket (not a real system write). Requires that the user has "
                     "explicitly confirmed they want a ticket created; the agent must not call this "
                     "speculatively. Returns a mock ticket_id.",
        inputSchema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string"},
                "ticket_type": {"type": "string", "description": "e.g. pto_request, equipment_replacement, benefits_question, conduct_concern"},
                "summary": {"type": "string"},
                "user_confirmed": {"type": "boolean", "description": "Must be true; agent must have obtained explicit user confirmation before calling."},
            },
            "required": ["employee_id", "ticket_type", "summary", "user_confirmed"],
        },
    ),
    Tool(
        name="check_policy_compliance",
        description="Composite check combining policy retrieval with simple rule evaluation for common "
                     "compliance questions (e.g. workation duration limits, expense thresholds). Returns the "
                     "relevant policy citations plus a structured compliance verdict where the rule is "
                     "deterministic; for judgment calls it returns 'requires_escalation'.",
        inputSchema={
            "type": "object",
            "properties": {
                "topic": {"type": "string", "enum": ["workation_duration", "expense_threshold"],
                          "description": "Which rule to check"},
                "value": {"type": "string", "description": "Number only: consecutive working days, or the amount in CHF"},
            },
            "required": ["topic", "value"],
        },
    ),
]


@app.list_tools()
async def list_tools() -> list[Tool]:
    return TOOLS


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    # _dispatch() is a plain synchronous function, and for RAG tools it runs a
    # CPU-bound embedding computation + Chroma query that can take several
    # seconds. Calling it directly here would block this process's single
    # asyncio event loop for that entire duration -- during which it cannot
    # respond to ANY other concurrent request on this same MCP session,
    # including the app's own health-check liveness probe (a fast list_tools()
    # call). This was diagnosed from a real Render deployment: Render's health
    # check (5s timeout) intermittently failed and briefly took the instance
    # down with a 502, self-recovering seconds later -- exactly the pattern
    # expected if a concurrent chat request's RAG tool call was blocking the
    # event loop right when a health check probe arrived. Running the
    # synchronous dispatch in a thread via asyncio.to_thread() keeps the event
    # loop free to handle other requests concurrently.
    result = await asyncio.to_thread(_dispatch, name, arguments)
    return [TextContent(type="text", text=json.dumps(result, indent=2))]


def _dispatch(name: str, args: dict) -> dict:
    if name == "search_policy_documents":
        try:
            hits = rag_search(args["query"], top_k=args.get("top_k", 5))
        except RagUnavailableError as e:
            return {"error": f"Policy search is temporarily unavailable: {e}"}
        return {"scope": POLICY_SCOPE, "results": hits}

    if name == "get_policy_section":
        try:
            section = rag_get_section(args["doc_id"], args["section_heading"])
        except RagUnavailableError as e:
            return {"error": f"Policy lookup is temporarily unavailable: {e}"}
        if not section:
            return {"error": f"No section '{args['section_heading']}' found in {args['doc_id']}"}
        return section | {"scope": POLICY_SCOPE}

    if name == "lookup_employee_profile":
        emp = _find_employee(args["employee_id"])
        if not emp:
            return {"error": f"No employee found with id {args['employee_id']}"}
        return emp | {"remote_work_note": _remote_work_note(emp), "benefits_entitlement": _entitlements(emp)}

    if name == "check_pto_balance":
        pto = _find_pto(args["employee_id"])
        if not pto:
            return {"error": f"No PTO record found for employee {args['employee_id']}"}
        return pto

    if name == "lookup_benefits_status":
        ben = _find_benefits(args["employee_id"])
        if not ben:
            return {"error": f"No benefits record found for employee {args['employee_id']}"}
        # "enrolled" and "eligible" can differ, e.g. when a benefit has not been elected yet.
        entitlement = _entitlements(_find_employee(args["employee_id"]))
        entitlement["note"] = "Eligible does not mean enrolled. If the record shows no enrollment, say so."
        return ben | {"benefits_entitlement": entitlement}

    if name == "create_mock_hr_ticket":
        if not args.get("user_confirmed"):
            return {"error": "Refused: user_confirmed must be true. This is a mock write action and requires "
                              "explicit user confirmation before creation."}
        tickets = _load("hr_tickets.json")
        new_id = f"HR-2026-{1000 + len(tickets['tickets']) + 1}"
        ticket = {
            "ticket_id": new_id,
            "employee_id": args["employee_id"],
            "type": args["ticket_type"],
            "summary": args["summary"],
            "status": "open",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mock": True,
        }
        # NOTE: appended in-memory only for this process; not persisted to disk in this
        # demo implementation, to keep the mock data deterministic across runs.
        return {"created_ticket": ticket, "note": "This is a MOCK ticket; no real HR system was modified."}

    if name == "check_policy_compliance":
        topic = args["topic"]
        value = args["value"]
        try:
            citations = rag_search(f"{topic} policy limits", top_k=3)
        except RagUnavailableError as e:
            citations = []
        verdict = "requires_escalation"
        detail = "No deterministic rule matched; defer to retrieved policy text and human judgment."

        if topic == "workation_duration":
            try:
                days = int(value)
                if days <= 20:
                    verdict = "compliant"
                    detail = f"{days} consecutive working days is within the 20-day workation limit (POL-002 Sec. 3)."
                else:
                    verdict = "non_compliant"
                    detail = (f"{days} consecutive working days exceeds the 20-day workation limit and requires "
                              f"Legal escalation per POL-002 Sec. 3.")
            except ValueError:
                pass

        elif topic == "expense_threshold":
            try:
                chf = float(value)
                if chf < 200:
                    verdict = "auto_approved"
                    detail = "Under CHF 200: auto-approved upon manager sign-off (POL-004 Sec. 6)."
                elif chf <= 1000:
                    verdict = "manager_and_finance_review"
                    detail = "CHF 200-1000: requires manager approval plus Finance review (POL-004 Sec. 6)."
                else:
                    verdict = "director_approval_required"
                    detail = "Over CHF 1000: requires director approval plus Finance review (POL-004 Sec. 6)."
            except ValueError:
                pass

        return {"topic": topic, "value": value, "verdict": verdict, "detail": detail, "citations": citations}

    return {"error": f"Unknown tool: {name}"}


def _warmup_rag():
    """
    Open the Chroma collection AND perform one trivial real query at MCP server
    startup, rather than lazily on the first real search_policy_documents call.
    This keeps the "expensive first call" cost out of any user-facing chat request.

    Just opening the collection (_get_collection()) is NOT sufficient warmup on
    its own: the attached ONNXMiniLM_L6_V2 embedding function downloads its model
    lazily, only on the first actual embedding computation inside collection.query()
    /collection.add() -- not when the collection object itself is merely opened.
    This was caught in a real Render deployment: warmup logs showed "RAG stack
    ready" completing quickly, but the model then downloaded live (~12s, visible as
    a tqdm progress bar in the logs) during a user's first real chat message,
    adding unexpected latency to that request instead of happening during startup
    as intended. Running one throwaway query here forces the real download/load to
    happen during warmup instead.

    This step is much lighter than it originally was: an earlier version used
    sentence-transformers (torch-backed), whose memory footprint caused repeated
    out-of-memory crashes on Render's free tier in practice -- see ai-tooling.md.
    The current onnxruntime-based embedding function is dramatically lighter. All
    output during this is routed to stderr (never stdout, which is reserved for
    the MCP protocol once the stdio loop below starts).
    """
    print("[mcp_server] warming up RAG stack (embedding model + vector index)...", file=sys.stderr, flush=True)
    try:
        from rag.retrieve import search_policy_documents
        search_policy_documents("warmup", top_k=1)
        print("[mcp_server] RAG stack ready.", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[mcp_server] RAG warmup failed ({e}); RAG-backed tools will error until this is resolved "
              f"(run `python -m rag.ingest` if the index hasn't been built yet).", file=sys.stderr, flush=True)


async def main():
    _warmup_rag()
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
