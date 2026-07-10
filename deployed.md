# Deployment Notes

## Deployed URL

`https://hr-agent-rag.onrender.com`

## Health endpoint

`https://hr-agent-rag.onrender.com/health`

Expected healthy response:
```json
{"app": "ok", "mcp": "ok", "mcp_tool_count": 7}
```

## Platform

Render (free tier), single web service, deployed via `render.yaml`. Build steps: install
Python dependencies, build the policy RAG index (`python -m rag.ingest`), build the React
frontend (`npm run build`), then start `uvicorn app.backend.main:app`.

## Cold-start behavior

Render's free tier spins the service down after ~15 minutes of inactivity. On the next request:

- Cold start includes: container boot, then the MCP server subprocess launching and warming up
  the RAG stack (opening the persisted Chroma collection **and performing one real query**,
  which forces its attached ONNX embedding model to fully download and load — see
  `ai-tooling.md` item 18) **before** the app finishes startup and can serve any request — see
  `[startup]` logs. This warmup happens once per container start, not per request, and does
  **not** block the app from binding its port / answering `/health` (see the liveness-vs-readiness
  note in `ai-tooling.md` item 14) — Render's own deploy health check succeeds immediately
  regardless of warmup duration.
- **A real Render deployment initially crash-looped** with "Ran out of memory (used over 512MB)"
  during this warmup step, because the original embedding backend (`sentence-transformers`,
  torch-backed) was too memory-heavy for the free tier's 512MB limit. This was fixed by switching
  to Chroma's built-in `ONNXMiniLM_L6_V2` embedding function (onnxruntime-based, no torch) — see
  `ai-tooling.md` item 15 for the full incident and fix.
- **Measured RAG-stack warmup time (Render, confirmed via logs)**: ~29 seconds end to end
  (subprocess launch through the embedding model's real ~79MB download and load completing) —
  this is the one-time cost paid at container start, not per request. This number reflects the
  item-18 fix, which moved the model's real load into this warmup window instead of a user's
  first chat message; before that fix, warmup itself looked fast (~11s) but the actual model load
  still happened later, live, adding unexpected latency to whichever chat request came first.
- **Measured cold-start latency, first chat response** (from a spun-down state / a fresh deploy,
  including the RAG warmup above plus the request's own Groq round-trip(s)): ~45s.
- **Measured warm-start latency** (subsequent requests, once the container and RAG stack are
  already warm): typically single-digit seconds for a one-tool-call question up to ~15-20s for a
  multi-step workflow question (e.g. the remote-work eligibility demo task, which can involve
  3-4 tool calls including a follow-up policy lookup for exact wording) — consistent with the
  latencies reported in `design-and-evaluation.md` Section 5.2 (local p50 16.6s / p95 35.8s).
  Most of this is the agent's own tool-call round trips (Groq + MCP), not infrastructure warmup.

To avoid a cold start affecting the graded demo recording, hit `/health` a couple of minutes
before recording starts, and confirm it returns `"mcp": "ok"` (not just a 200 status) before
proceeding — an in-progress warmup will still be caught by `/health`'s live MCP check rather
than reporting falsely healthy.

## Environment variables configured in Render

- `GROQ_API_KEY` (set via Render dashboard, not committed to the repo)
- `HR_AGENT_MODEL` = `llama-3.3-70b-versatile`
- `CORS_ORIGINS` = `*` (single-service deployment serves the frontend from the same origin, so
  this is mainly relevant for local dev against a deployed backend)

## Known exceptions / issues

The deployed URL was unreachable or degraded four times before final submission, all resolved
— see `ai-tooling.md` items 14 (port-binding blocked by startup awaiting RAG warmup, plus a
related `anyio` cross-task bug), 15 (out-of-memory crash-loop from the `sentence-transformers`
embedding backend, fixed by switching to `ONNXMiniLM_L6_V2`), 16 (frontend "Failed to fetch"
from a hardcoded `localhost` fallback URL), and 19 (intermittent health-check-timeout 502s
caused by a blocking synchronous RAG call inside the async MCP tool handler, fixed with
`asyncio.to_thread()`). A fifth, non-breaking issue (item 18: warmup opened the vector index but
didn't actually trigger the embedding model's real load, so it happened live during a user's
first message instead) was also found and fixed post-deployment.

As of this writing, both required demo workflows (PTO request guidance for E1001, remote work
eligibility for E1003) have been confirmed working end-to-end on the live deployed URL multiple
times, across multiple deploys, with correct citations and tool traces visible in the UI, and no
outstanding known issues.