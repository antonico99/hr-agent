# Deployment Notes

## Deployed URL

`https://<fill-in-after-render-deploy>.onrender.com`

## Health endpoint

`https://<fill-in-after-render-deploy>.onrender.com/health`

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
  the RAG stack (opening the persisted Chroma collection, which lazily initializes its attached
  ONNX embedding function) **before** the app finishes startup and can serve any request — see
  `[startup]` logs. This warmup happens once per container start, not per request, and does
  **not** block the app from binding its port / answering `/health` (see the liveness-vs-readiness
  note in `ai-tooling.md`) — Render's own deploy health check succeeds immediately regardless of
  warmup duration.
- **A real Render deployment initially crash-looped** with "Ran out of memory (used over 512MB)"
  during this warmup step, because the original embedding backend (`sentence-transformers`,
  torch-backed) was too memory-heavy for the free tier's 512MB limit. This was fixed by switching
  to Chroma's built-in `ONNXMiniLM_L6_V2` embedding function (onnxruntime-based, no torch) — see
  `ai-tooling.md` for the full incident and fix. Locally, this dropped warmup time from up to
  60+ seconds down to under 1 second in testing; expect Render's free-tier CPU to be slower than
  a local dev machine but nowhere near the previous torch-based footprint.
- **Measured cold-start latency (Render)**: `<fill in after redeploying with the ONNX fix>`.
- **Measured warm-start latency** (subsequent requests, once the container and RAG stack are
  already warm): `<fill in — typically a few seconds up to ~30-40s depending on how many tool
  calls a given question requires; see the latency figures in design-and-evaluation.md Section
  5.2 for local-machine numbers as a reference point>`.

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

**Resolved before final submission**: the first deployment attempt crash-looped repeatedly with
Render's own event log reporting "Ran out of memory (used over 512MB) while running your code."
Root cause: the original embedding backend (`sentence-transformers`, which pulls in `torch`) was
too memory-heavy for Render's free-tier 512MB limit. Fixed by switching to Chroma's built-in
onnxruntime-based embedding function (`ONNXMiniLM_L6_V2`), which uses the same underlying
`all-MiniLM-L6-v2` model with a dramatically smaller runtime memory footprint and no `torch`
dependency at all. See `ai-tooling.md` for the full incident writeup, including how it was
diagnosed (Render's Events tab, not just the request logs).

`<Document here if the deployed URL was ever unreachable during grading after this fix, and why.>`