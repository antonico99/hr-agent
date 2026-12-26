# Northwind HR Agent

[![CI](https://github.com/antonico99/hr-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/antonico99/hr-agent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

An **agentic RAG assistant that answers HR questions and checks them against company policy**. It searches a policy corpus, looks up employee data through **MCP tools**, cites its sources and shows every tool call it made. The company, Northwind Robotics AG, and all its data are fictional.

**[Try the live app](https://hr-agent-rag.onrender.com)** (free tier, so the first load can take about a minute). Ask for example:

- *"I'm employee E1001. Can I take 3 days of PTO next week?"*
- *"I'm employee E1003. Can I work remotely from another canton for six weeks?"*

**What to look at**

- **Real MCP, not direct function calls:** the agent discovers 7 tools at runtime and calls them over the stdio protocol.
- **Safety in code, not only in the prompt:** the ticket tool itself refuses to run without explicit user confirmation.
- **No agent framework:** a small hand-written tool loop with retries, timeouts and clear error messages.
- **Runs in 512 MB:** embeddings use ONNX instead of PyTorch, after the first version ran out of memory in production.
- **Honest engineering log:** [21 real issues and their root causes](ai-tooling.md), from event-loop blocking to a retired model.

## Evaluation

28 questions covering policy lookups, multi-document questions, tool use, ambiguous requests and out-of-scope requests:

| Metric | Llama 3.3 70B, July 2026 | gpt-oss-120b, 24 Dec 2026 | gpt-oss-120b, 25 Dec 2026 |
|---|---|---|---|
| **Main answer correct, checked by hand** | not checked | 22 of 27 | **24 of 28** |
| of these, without any wrong or missing detail | not checked | 18 | **21** |
| Citation accuracy | 0.82 | 0.96 | 0.96 |
| Groundedness (cites a source) | 0.87 | 1.00 | 1.00 |
| Tool selection accuracy | 0.90 | 0.67 | 0.83 |
| Asks for missing information | 1.00 | 1.00 | 1.00 |
| Escalates sensitive questions | 1.00 | 1.00 | 1.00 |
| Declines out-of-scope questions | 2 of 3 | 2 of 3 | 2 of 3 |
| Latency p50 / p95 | 16.6 s / 35.8 s | 23.3 s / 83.3 s | 29.2 s / 164.4 s |

The December latencies include waiting for the free tier's per-minute limit. July and December are not a pure model comparison: the corpus, prompt and embedding runtime also changed.

**The automatic scores miss real errors**, so every December answer was also checked against the policies. The worst one: the agent presented Swiss parental leave as valid for a US office, and the scorer passed it because the answer ended with "contact People Operations". The [latest review](evaluation/results/2026-12-25-review.md) lists every failure and its fix. A [repeat of the seven problem questions](evaluation/results/2026-12-26-repeat-review.md) improved three and made two worse, one with an invented policy. The agent now checks cited policies and weekdays in code. The full evaluation has not been repeated since, so the score stays 24 of 28. Method and limits: [design and evaluation](design-and-evaluation.md).

## Architecture

```mermaid
flowchart LR
  U[React chat UI] -->|/chat| F[FastAPI]
  F --> O[Agent loop]
  O -->|tool-use API| G[(Groq: gpt-oss-120b)]
  O -->|MCP over stdio| M[MCP server: 7 tools]
  M --> R[(Chroma + ONNX embeddings: 14 policies)]
  M --> D[(Mock employee, PTO, benefits data)]
```

Everything runs as one Render web service. The MCP server starts once with the app and is reused for every request.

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
git clone https://github.com/antonico99/hr-agent.git
cd hr-agent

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

## Running tests (CI/CD)

```bash
pytest tests/ -v
```

Tests cover: chunking correctness, MCP tool dispatch logic against mock data, a real
end-to-end MCP stdio protocol round-trip (tool discovery + tool calls), and the agent loop with
a stand-in model. GitHub Actions
(`.github/workflows/ci.yml`) runs these on every push/PR, plus a frontend build and a FastAPI
import check.

## Running the evaluation

```bash
# Local, in-process (requires GROQ_API_KEY set)
python -m evaluation.run_eval --mode local

# Against a deployed instance
python -m evaluation.run_eval --mode http --base-url https://hr-agent-rag.onrender.com

# Retrieval top-k ablation (no LLM calls needed)
python -m evaluation.ablation_topk
```

**This is resumable.** Groq's free tier has a daily token quota (200k tokens/day for
`gpt-oss-120b` in December 2026), which the 28-question eval set can approach or exceed in a single sitting, especially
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
- **A chat response comes back as "The model had trouble formatting a tool call..."**: the
  model occasionally emits malformed function-call syntax, which Groq's API rejects. The app already retries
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
  is a mock write action by design.
- Ambiguous requests (missing employee ID, unclear dates) trigger a clarifying question rather
  than a guess.
- Sensitive workplace-conduct questions are routed toward human escalation rather than answered
  definitively.

Full rationale in `design-and-evaluation.md`.

## Background and license

Started as a project for the Quantic MSc in AI Engineering. [How AI tools were used](ai-tooling.md) is documented openly. Released under the [MIT License](LICENSE).
