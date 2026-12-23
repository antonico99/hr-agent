"""
FastAPI web application.

Endpoints:
  POST /chat    - main chat endpoint; runs the agent orchestrator and returns
                  the final answer, citations, and a concise tool-call trace.
  GET  /health  - liveness check; also reports MCP/RAG readiness status.

Run locally:  uvicorn app.backend.main:app --port 8000

Performance note: the MCP server subprocess (and RAG-stack warmup: embedding
model + vector index) is started ONCE when this app starts up, and that single
connection is reused for every /chat request for the lifetime of the process.

Startup architecture note -- liveness vs readiness: MCP/RAG warmup is launched
as a BACKGROUND task from `lifespan`, not awaited before startup completes. This
matters a lot on a resource-constrained host like Render's free tier: an earlier
version awaited full MCP warmup during `lifespan` startup, which blocks uvicorn
from binding its port until warmup finishes. On a slow/constrained instance,
warmup taking longer than expected meant the port was never bound in time, Render's
deploy health check saw "no open ports" repeatedly, and the deploy was marked
failed outright -- confirmed in practice against a real Render deployment (see
ai-tooling.md). Separating "the process is up and answering HTTP" (liveness) from
"the agent is ready to do real work" (readiness) means the port binds immediately
regardless of how long warmup takes, and only `/chat` (which actually needs a
working agent) waits on readiness, with a generous timeout and a clear message if
that wait is exceeded.
"""
import os
import sys
import time
import asyncio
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

# How long /chat is willing to wait for MCP/RAG warmup to finish, if a request
# arrives before it's done (e.g. someone hits the app right after a cold deploy).
# Generous on purpose -- see the module docstring for why this no longer blocks
# the port from binding, so being generous here carries little downside.
CHAT_READINESS_TIMEOUT_S = 240.0


async def _mcp_lifecycle(app: FastAPI):
    """
    Owns the entire lifecycle of the shared MCP client in a single task: enter,
    signal readiness, wait until shutdown is requested, then exit. This all has to
    happen within one task because anyio's cancel scopes (used internally by the
    MCP SDK's stdio_client) are tied to the task that created them -- calling
    __aenter__ from one task and __aexit__ from another raises "Attempted to exit
    cancel scope in a different task than it was entered in", which was observed
    in practice both locally and in a real Render deploy log with an earlier,
    simpler (but incorrect) two-task design.
    """
    try:
        async with HRMCPClient() as client:
            app.state.mcp_client = client
            print("[startup] MCP server subprocess launched and tools discovered.", flush=True)
            app.state.mcp_ready_event.set()
            await app.state.mcp_shutdown_event.wait()
    except Exception as e:
        app.state.mcp_startup_error = str(e)
        print(f"[startup] MCP startup failed: {e}", flush=True)
        app.state.mcp_ready_event.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.mcp_client = None
    app.state.mcp_startup_error = None
    app.state.mcp_ready_event = asyncio.Event()
    app.state.mcp_shutdown_event = asyncio.Event()

    task = asyncio.create_task(_mcp_lifecycle(app))
    print("[startup] FastAPI is up; MCP/RAG warmup continuing in the background.", flush=True)
    try:
        yield
    finally:
        app.state.mcp_shutdown_event.set()
        try:
            await asyncio.wait_for(task, timeout=10.0)
        except Exception:
            pass
        print("[shutdown] MCP server subprocess closed.", flush=True)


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
    rate_limited: bool = False


async def _get_ready_mcp_client(app: FastAPI) -> HRMCPClient:
    """Wait for the background MCP/RAG warmup to finish (if it hasn't already),
    then return the shared client.

    Note: this deliberately does NOT attempt to transparently restart a dead MCP
    subprocess from within a request handler. An earlier version tried that, but
    doing so means calling HRMCPClient.__aenter__()/__aexit__() from yet another
    task than the one that owns the client's lifecycle (_mcp_lifecycle) -- the
    same anyio cross-task cancel-scope violation this design was built to avoid in
    the first place (see _mcp_lifecycle's docstring). For a single-instance
    free-tier deployment, surfacing a clear error and relying on Render's own
    process restart-on-crash behavior is a simpler and more correct trade-off than
    a same-request self-heal that risks reintroducing that bug.
    """
    try:
        await asyncio.wait_for(app.state.mcp_ready_event.wait(), timeout=CHAT_READINESS_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise RuntimeError(
            f"The HR Assistant is still warming up (policy search index) after "
            f"{CHAT_READINESS_TIMEOUT_S:.0f}s. Please try again shortly."
        )

    if app.state.mcp_startup_error:
        raise RuntimeError(f"HR Assistant failed to start up: {app.state.mcp_startup_error}")

    mcp_client: HRMCPClient = app.state.mcp_client
    try:
        print("[chat] liveness-probing shared MCP client...", flush=True)
        await mcp_client.discover_tools()
        print("[chat] shared MCP client is alive, reusing it.", flush=True)
    except Exception as e:
        raise RuntimeError(
            f"The HR Assistant's tool connection appears to have gone down ({e}). "
            "This should be rare; if it persists, the service needs a restart."
        )
    return mcp_client


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    print(f"[chat] received: {req.message!r}", flush=True)
    history = _SESSIONS.get(req.session_id, [])
    start = time.perf_counter()
    try:
        mcp_client = await _get_ready_mcp_client(app)
        print("[chat] calling run_agent()...", flush=True)
        result = await run_agent(req.message, conversation_history=history, mcp=mcp_client)
        print("[chat] run_agent() returned.", flush=True)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=503, detail=f"Agent execution failed: {e}")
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
        rate_limited=result.rate_limited,
    )


@app.get("/health")
async def health():
    """Reports app liveness always with HTTP 200 (so Render's port/health check
    passes as soon as the process is up), plus a best-effort MCP/RAG readiness
    status in the body for humans/debugging -- not gated behind readiness itself."""
    if not app.state.mcp_ready_event.is_set():
        return {"app": "ok", "mcp": "warming_up"}
    if app.state.mcp_startup_error:
        return {"app": "ok", "mcp": f"error: {app.state.mcp_startup_error}"}
    try:
        mcp_client: HRMCPClient = app.state.mcp_client
        tools = await mcp_client.discover_tools()
        return {"app": "ok", "mcp": "ok", "mcp_tool_count": len(tools)}
    except Exception as e:
        return {"app": "ok", "mcp": f"error: {e}"}


_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
