"""
FastAPI web application.

Endpoints:
  POST /chat    - main chat endpoint; runs the agent orchestrator and returns
                  the final answer, citations, and a concise tool-call trace.
  GET  /health  - liveness + MCP connectivity check.

Run locally:  uvicorn app.backend.main:app --reload --port 8000

Performance note: the MCP server subprocess (and, on first RAG tool use, the
sentence-transformers embedding model) is started ONCE when this app starts up
(see the `lifespan` context manager below), and that single connection is reused
for every /chat request for the lifetime of the process. Launching a fresh MCP
subprocess per request would re-pay that embedding-model-load cost on every
single message, which is the main reason an earlier version of this app felt
slow -- see design-and-evaluation.md for the before/after latency notes.
"""
import os
import sys
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import asdict

from dotenv import load_dotenv
load_dotenv()  # reads .env in the project root into os.environ, if present

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from agent.orchestrator import run_agent
from agent.mcp_client import HRMCPClient


@asynccontextmanager
async def lifespan(app: FastAPI):
    mcp_client = HRMCPClient()
    await mcp_client.__aenter__()
    app.state.mcp_client = mcp_client
    print("[startup] MCP server subprocess launched and tools discovered.")
    try:
        yield
    finally:
        await mcp_client.__aexit__(None, None, None)
        print("[shutdown] MCP server subprocess closed.")


app = FastAPI(title="Northwind Robotics HR Agent API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory per-session conversation history, keyed by session_id. Fine for a
# free-tier single-instance deployment / demo; not intended for multi-instance scale.
_SESSIONS: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class TraceStepOut(BaseModel):
    tool_name: str
    tool_arguments: dict
    tool_output_summary: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    trace: list[TraceStepOut]
    escalated: bool
    latency_ms: int


async def _get_mcp_client_with_reconnect(app: FastAPI) -> HRMCPClient:
    """Return the shared MCP client, restarting it once if the subprocess died
    (e.g. crashed) since the last request, rather than failing every request
    thereafter until the app is manually restarted."""
    mcp_client: HRMCPClient = app.state.mcp_client
    try:
        print("[chat] liveness-probing shared MCP client...", flush=True)
        await mcp_client.discover_tools()
        print("[chat] shared MCP client is alive, reusing it.", flush=True)
        return mcp_client
    except Exception as e:
        print(f"[chat] MCP client appears dead ({e}); restarting the subprocess once.", flush=True)
        try:
            await mcp_client.__aexit__(None, None, None)
        except Exception:
            pass
        new_client = HRMCPClient()
        await new_client.__aenter__()
        app.state.mcp_client = new_client
        return new_client


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    print(f"[chat] received: {req.message!r}", flush=True)
    history = _SESSIONS.get(req.session_id, [])
    start = time.perf_counter()
    try:
        mcp_client = await _get_mcp_client_with_reconnect(app)
        print("[chat] calling run_agent()...", flush=True)
        result = await run_agent(req.message, conversation_history=history, mcp=mcp_client)
        print("[chat] run_agent() returned.", flush=True)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {e}")
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    # Persist updated history: append user turn + assistant final turn (plain text,
    # not the full tool_use scaffolding, to keep re-sent history compact).
    history = history + [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": result.final_answer},
    ]
    _SESSIONS[req.session_id] = history[-20:]  # cap history length

    return ChatResponse(
        answer=result.final_answer,
        citations=result.citations,
        trace=[TraceStepOut(**asdict(s)) for s in result.trace],
        escalated=result.escalated,
        latency_ms=elapsed_ms,
    )


@app.get("/health")
async def health():
    status = {"app": "ok", "mcp": "unknown"}
    try:
        mcp_client: HRMCPClient = app.state.mcp_client
        tools = await mcp_client.discover_tools()
        status["mcp"] = "ok"
        status["mcp_tool_count"] = len(tools)
    except Exception as e:
        status["mcp"] = f"error: {e}"
    return status


_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
