# Northwind Robotics HR Agent — Agentic RAG System

An agentic AI system that helps employees complete HR policy and operations tasks for
**Northwind Robotics AG**, a fictional Swiss robotics company. Combines a Retrieval-Augmented
Generation (RAG) layer over a synthetic HR policy corpus with an agentic tool-use layer that
calls MCP-exposed tools over mock structured employee data (profiles, PTO balances, benefits,
tickets).

Built for the Quantic MSAIE "AI Engineering Techniques and Architectures" project.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Single Render Web Service                       │
│                                                                       │
│  ┌────────────────┐      ┌─────────────────────────────────────┐    │
│  │  React Chat UI  │◄────►│         FastAPI Backend             │    │
│  │ (built + served │      │  /chat  /health                     │    │
│  │  as static      │      │                                      │    │
│  │  files)         │      │  ┌───────────────────────────────┐  │    │
│  └────────────────┘      │  │     Agent Orchestrator         │  │    │
│                           │  │  (Groq Llama 3.3 + tool-use loop)      │  │    │
│                           │  └──────────────┬────────────────┘  │    │
│                           │                 │ MCP client (stdio) │    │
│                           │                 ▼                    │    │
│                           │  ┌───────────────────────────────┐  │    │
│                           │  │      MCP Server (subprocess)   │  │    │
│                           │  │  7 tools:                      │  │    │
│                           │  │   search_policy_documents       │  │    │
│                           │  │   get_policy_section             │  │    │
│                           │  │   lookup_employee_profile        │  │    │
│                           │  │   check_pto_balance               │  │    │
│                           │  │   lookup_benefits_status           │  │    │
│                           │  │   create_mock_hr_ticket             │  │    │
│                           │  │   check_policy_compliance            │  │    │
│                           │  └──────┬──────────────────┬─────────┘  │    │
│                           │         │                  │            │    │
│                           │         ▼                  ▼            │    │
│                           │  ┌────────────┐   ┌──────────────────┐  │    │
│                           │  │ RAG index   │   │  Mock JSON data   │  │    │
│                           │  │ (Chroma +   │   │  (employees, PTO,  │  │    │
│                           │  │ local       │   │  benefits, tickets) │  │    │
│                           │  │ embeddings) │   └──────────────────┘  │    │
│                           │  └────────────┘                          │    │
│                           └─────────────────────────────────────────┘    │
│                                          │                                │
│                                          ▼ (API call)                    │
│                              Groq API (Llama 3.3 70B)                    │
└─────────────────────────────────────────────────────────────────────┘
```

See `design-and-evaluation.md` for the full design rationale.

## Repository layout

```
policy_docs/        14 markdown policy documents (31 pages, verified via LibreOffice/pdfinfo rendering), the RAG corpus
mock_data/           synthetic employee, PTO, benefits, and ticket JSON data
rag/                  ingestion (chunking + embedding + Chroma indexing) and retrieval
mcp_server/           MCP server exposing the 7 HR tools over stdio
agent/                MCP client wrapper + Groq tool-use agent orchestrator
app/backend/          FastAPI app (/chat, /health), serves built frontend statically
app/frontend/         React + Vite chat UI
evaluation/           eval question set, evaluation harness, retrieval-k ablation
tests/                pytest unit tests + MCP protocol smoke tests
.github/workflows/    CI/CD pipeline
render.yaml           Render deployment blueprint
```

## Prerequisites

- Python 3.12
- Node.js 20+
- A Groq API key, free & no credit card required (console.groq.com)

## Local setup

```bash
git clone <your-repo-url>
cd hr-agent-rag

# Python environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Environment variables
cp .env.example .env
# then edit .env and set GROQ_API_KEY

# Build the policy RAG index (downloads the local embedding model on first run)
python -m rag.ingest

# Frontend dependencies
cd app/frontend && npm install && cd ../..
```

## Running locally

**Option A — frontend dev server + backend, two terminals (best for frontend iteration):**

```bash
# Terminal 1
uvicorn app.backend.main:app --port 8000

# Terminal 2
cd app/frontend && npm run dev
# open http://localhost:5173
```

**Option B — single process (matches production deployment):**

```bash
cd app/frontend && npm run build && cd ../..
uvicorn app.backend.main:app --port 8000
# open http://localhost:8000
```

Note: deliberately **no `--reload` flag**. On Windows, `uvicorn --reload` watches the entire
project directory by default, including `.venv` — the first time certain packages
(numpy, onnxruntime, etc.) write their compiled bytecode cache, the watcher sees that as a file
change and restarts the whole server mid-request, tearing down and relaunching the MCP
subprocess repeatedly. If you want auto-reload during active development, scope it explicitly:
`uvicorn app.backend.main:app --reload --reload-dir app --reload-dir agent --reload-dir rag --reload-dir mcp_server --port 8000`.

Expect the first log lines after starting to look like this, and expect a real pause (seconds to
over a minute, machine-dependent) between "Started server process" and "Application startup
complete" — that's the one-time RAG-stack warmup described above, not a hang:

```
INFO:     Started server process [...]
[mcp_client] launching MCP server subprocess...
[mcp_client] MCP session initialized in <N>s.
[startup] MCP server subprocess launched and tools discovered.
INFO:     Application startup complete.
```

The MCP server is launched **once**, when FastAPI starts (see `lifespan` in
`app/backend/main.py`), and that single connection is reused for every `/chat` request for the
life of the process — it is not relaunched per request. On startup, the MCP server also
pre-warms the RAG stack (loads the embedding model, opens the Chroma index) before it starts
accepting protocol messages, so this one-time cost (which can take anywhere from a few seconds
to over a minute depending on the machine — see "Troubleshooting" below) is paid once at boot,
not on a user's first chat message. To run and inspect the MCP server standalone (e.g. for
debugging tool schemas):

```bash
python -m mcp_server.server
```

## Try it

Two example agentic tasks (see `design-and-evaluation.md` for the full expected tool-call
sequence of each):

- *"I'm employee E1001. Can I take 3 days of PTO next week?"* → PTO request guidance workflow
- *"I'm employee E1003. Can I work remotely from another canton for six weeks?"* → remote work
  eligibility workflow

## Running tests (CI/CD)

```bash
pytest tests/ -v
```

Tests cover: chunking correctness, MCP tool dispatch logic against mock data, and a real
end-to-end MCP stdio protocol round-trip (tool discovery + tool calls). GitHub Actions
(`.github/workflows/ci.yml`) runs these on every push/PR, plus a frontend build and a FastAPI
import check, before allowing deployment.

## Running the evaluation

```bash
# Local, in-process (requires GROQ_API_KEY set)
python -m evaluation.run_eval --mode local

# Against a deployed instance
python -m evaluation.run_eval --mode http --base-url https://<your-app>.onrender.com

# Retrieval top-k ablation (no LLM calls needed)
python -m evaluation.ablation_topk
```

**This is resumable.** Groq's free tier has a daily token quota (100k tokens/day at time of
writing), which the 28-question eval set can approach or exceed in a single sitting, especially
alongside manual testing on the same day. Progress is saved to `evaluation/eval_progress.json`
after every single question. If a run stops (rate limit hit, or anything else), rerunning the
exact same command later skips every already-completed question and continues from where it
left off — no lost work, no need to track which questions are done by hand. Use `--reset` to
discard all progress and start over, or `--redo Q20,Q21,...` to force specific question IDs to
be re-run (e.g. after fixing a scoring bug) while leaving everything else untouched.

Results are written to `evaluation/eval_results.json` and `evaluation/ablation_topk_results.json`.
See `design-and-evaluation.md` for reported metrics.

## Troubleshooting

A number of real issues came up getting this running end-to-end on Windows; see
`ai-tooling.md` for the full list with root causes. The short version, if something looks stuck
or broken:

- **Chat request hangs with no server-side log output at all**: check that `.env` is in the
  project root (not a subfolder) and contains a real `GROQ_API_KEY` — `python-dotenv` only
  loads it if `load_dotenv()` runs, which happens automatically in `app/backend/main.py`, but
  only if `.env` is where it expects to find it.
- **Startup takes a long time** (tens of seconds, sometimes over a minute) before "Application
  startup complete": this is the RAG stack (embedding model + vector index) warming up, which
  is expected — see the log lines shown above. It happens once per server start, not per
  request. If it feels unreasonably slow, check whether Windows Defender (or another real-time
  antivirus) is scanning your project folder / `.venv` — excluding both from real-time scanning
  is a common, well-known fix for slow first-time Python ML library imports on Windows.
- **A chat response comes back as "The model had trouble formatting a tool call..."**: this is
  a known, intermittent quirk of `llama-3.3-70b-versatile` on Groq's function-calling API,
  where the model occasionally emits malformed function-call syntax. The app already retries
  automatically (see `agent/orchestrator.py`); if it still fails after 3 attempts, just resend
  the same message — it usually succeeds on the next try.
- **A response mentions "Groq's free-tier daily token limit"**: this is an actual quota hit, not
  a bug — wait for the time indicated in the message (Groq resets daily) and try again.

## Deployment

See `deployed.md` for the live URL and cold-start notes. To deploy your own copy to Render:

1. Push this repo to GitHub.
2. In Render, create a new Blueprint from `render.yaml` (or a manual Web Service using the
   build/start commands in that file).
3. Set the `GROQ_API_KEY` environment variable in the Render dashboard (not committed to
   the repo).
4. Render builds the frontend, builds the RAG index, and starts the FastAPI service, which
   serves the chat UI, `/chat`, and `/health` all from one process.

## Safety guardrails (summary)

- The agent never answers a policy question without first calling `search_policy_documents`.
- `create_mock_hr_ticket` refuses to execute unless `user_confirmed: true` is set, and the
  system prompt instructs the agent to only set that after explicit user confirmation — this
  is a mock write action by design, per the project's "prevent irreversible actions" requirement.
- Ambiguous requests (missing employee ID, unclear dates) trigger a clarifying question rather
  than a guess.
- Sensitive workplace-conduct questions are routed toward human escalation rather than answered
  definitively.

Full rationale in `design-and-evaluation.md`.
