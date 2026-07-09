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
  the RAG stack (loading the `sentence-transformers` embedding model into memory, opening the
  persisted Chroma collection) **before** the app finishes startup and can serve any request —
  see `[startup]` logs. This warmup happens once per container start, not per request.
- **Locally, this warmup step alone was observed taking anywhere from ~6 seconds to over 60
  seconds** depending on the machine (see `ai-tooling.md` for the investigation) — expect Render's
  free-tier CPU allocation to land somewhere in a similar range, possibly slower. This is on top
  of, not instead of, Render's own container cold-boot time.
- **Measured cold-start latency (Render)**: `<fill in after first deploy — budget for this being
  potentially 30-90+ seconds combined, given the local warmup timing above; if it's
  surprisingly fast, update this with the real number>`.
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

## Known exceptions / issues (fill in if applicable)

`<Document here if the deployed URL was ever unreachable during grading, and why, per the
project's allowance for documenting an exceptional deployment issue.>`
