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

- Cold start includes: container boot, loading the `sentence-transformers` embedding model
  into memory (used by `search_policy_documents` / `check_policy_compliance`), and opening the
  persisted Chroma collection.
- **Measured cold-start latency**: `<fill in after first deploy — typically 20-60s on Render
  free tier for a service with a ~500MB-1GB Python dependency footprint>`.
- **Measured warm-start latency** (subsequent requests): `<fill in — typically 1-6s depending
  on how many tool calls a given question requires>`.

To avoid a cold start affecting the graded demo recording, hit `/health` once a minute or two
before recording starts.

## Environment variables configured in Render

- `GROQ_API_KEY` (set via Render dashboard, not committed to the repo)
- `HR_AGENT_MODEL` = `llama-3.3-70b-versatile`
- `CORS_ORIGINS` = `*` (single-service deployment serves the frontend from the same origin, so
  this is mainly relevant for local dev against a deployed backend)

## Known exceptions / issues (fill in if applicable)

`<Document here if the deployed URL was ever unreachable during grading, and why, per the
project's allowance for documenting an exceptional deployment issue.>`
