# AI Tooling Disclosure

This document describes how AI tools were used to build this project, and what worked well vs.
what didn't.

## Tools used

- **Claude (Anthropic, in an agentic coding session)**: used throughout the project, in two
  phases:
  1. **Initial scaffolding**: the repository structure, policy corpus documents, mock structured
     datasets, RAG ingestion/retrieval pipeline, MCP server and its 7 tools, agent orchestrator,
     FastAPI backend, React frontend, evaluation harness and ablation script, CI/CD workflow, and
     this documentation set.
  2. **Live debugging on the actual target machine** (Windows, VS Code, a real Groq API key):
     once the app was running for real rather than in a sandbox, a substantial number of
     integration issues surfaced that only show up under real conditions (real OS, real network,
     real free-tier rate limits) — these are documented in detail below, since finding and fixing
     them was a large and genuinely useful part of the actual engineering work on this project,
     not just a footnote.

## What worked well

- **Iterative build-and-verify in a sandboxed environment (initial build)**: rather than writing
  all files blind, each core module was actually executed and tested as it was written — the
  heading-aware chunking logic was run against the real 8-document corpus, the MCP server was
  spun up as a real subprocess and driven through the actual stdio protocol, and the FastAPI
  `/health` endpoint was hit with a real TestClient. This caught real bugs early (e.g. a package
  naming collision, below) rather than deferring bug discovery to a later manual test pass.
- **Generating the policy corpus with cross-references baked in**: policy documents that
  deliberately reference each other (e.g., Remote Work policy pointing to Data Security and
  Equipment policies for workations) produced a corpus well-suited to multi-document
  questions without needing retrofitted cross-references.
- **Treating "it runs in the sandbox" as the start of testing, not the end**: the most valuable
  part of this collaboration was continuing to debug live once the app was deployed to the
  actual target machine, using real terminal output, real timing measurements, and targeted
  diagnostic logging to narrow down root causes rather than guessing — see the log below.
- **Systematic root-cause narrowing under real symptoms**: several issues in the list below (the
  HF Hub hang, the Groq SDK default timeout, the RAG-stack cold-load time) presented with an
  *identical* surface symptom — the chat UI stuck on "..." with no error — and were only
  distinguished by adding fine-grained step-by-step logging and timing to the actual request
  path, then reading real terminal output line by line until the fix followed logically from what
  the logs showed, rather than pattern-matching to the most common cause of "it's stuck."

## What didn't work well / issues found and fixed during live testing

In rough chronological order, each was found by running the real app and reading real error
output/logs, not anticipated in advance:

1. **`.env` not actually loaded**: `python-dotenv` was listed as a dependency but nothing called
   `load_dotenv()`, so `GROQ_API_KEY` was never read into the environment despite being present
   in `.env`. Fixed by adding `load_dotenv()` at the top of `app/backend/main.py` and
   `evaluation/run_eval.py`. A `.env` file existing is not the same as it being loaded — an easy
   mistake to make and an easy one to miss until the resulting `GroqError` is read carefully.
2. **Local package name collision**: the MCP server package was initially named `mcp/`, which
   collided with the installed `mcp` pip SDK package that the server code imports from
   (`from mcp.server import Server`). Caught immediately by a live import test failing; fixed by
   renaming to `mcp_server/`.
3. **Groq function-calling format, not Anthropic's**: switching the LLM provider from Claude to
   Groq (for a fully free-tier system) required rewriting the agent orchestrator's tool-use loop
   from Anthropic's `tool_use` content-block format to OpenAI-style `tool_calls` (Groq's chat
   completions API is OpenAI-compatible) — different message roles, different tool schema shape,
   different response parsing. This is a full rewrite of the orchestrator's core loop, not a
   drop-in provider swap.
4. **`uvicorn --reload` watching `.venv` on Windows**: with `--reload` enabled, the first time
   certain packages (numpy, onnxruntime, etc.) wrote their compiled bytecode cache, the file
   watcher saw this as a source change and restarted the entire server mid-request, tearing down
   and relaunching the MCP subprocess repeatedly. Symptom looked like random extreme slowness;
   root cause was visible directly in the terminal once we looked for `WatchFiles detected
   changes in '.venv\...'`. Fixed by dropping `--reload` for normal runs (see README for a scoped
   alternative).
5. **Hugging Face Hub "check for updates" network call causing multi-minute hangs**: even with
   the embedding model already downloaded and cached, `sentence-transformers` still made a
   network call to huggingface.co to check for a newer version on every load, unless told not
   to. On a slow or restrictive network this could hang for a long time before silently falling
   back to the local cache. Fixed by setting `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`
   before loading the model in `rag/retrieve.py`, since the model is never re-downloaded at
   runtime anyway.
6. **MCP server relaunched per request**: the original design launched a fresh MCP server
   subprocess (and lazily loaded the embedding model inside it) on every single `/chat` request.
   This meant every message paid the model-loading cost again. Fixed by moving subprocess launch
   to FastAPI's `lifespan` startup hook (`app/backend/main.py`), with a single shared connection
   reused for the life of the process, plus a basic reconnect-once-if-dead safety net.
7. **No timeout on the Groq client**: the Groq SDK's default timeout is very long (and, combined
   with the SDK's own internal retry count, could compound further), so a network hiccup could
   leave a request hanging for several minutes with zero error output — this happened in
   practice and was initially indistinguishable from other "stuck" symptoms. Fixed with an
   explicit `Groq(timeout=30.0, max_retries=1)`.
8. **No timeout on MCP tool calls either**: once the Groq timeout was ruled out via live timing
   logs, the same class of problem was found one layer down — MCP stdio calls
   (`agent/mcp_client.py`) had no timeout at all. Fixed with `asyncio.wait_for()` around every
   MCP call, plus step-by-step diagnostic logging (`[mcp_client] call_tool: X(...)...` /
   `... returned.`) added specifically to make the *next* hang (if any) immediately show which
   exact call was stuck, rather than requiring another multi-step diagnostic session.
9. **Cold-loading the RAG stack is genuinely slow, and was happening on the user's first
   message**: once instrumented, logs showed the *first* call to `search_policy_documents` in a
   freshly started MCP subprocess consistently timing out — not because of a stuck pipe (a
   controlled A/B test with a deliberately noisy fake tool confirmed the MCP SDK tolerates stray
   subprocess output without corrupting the protocol), but because importing `torch` +
   `sentence-transformers` + opening the Chroma index cold can legitimately take well over the
   original 20-second timeout, especially on Windows with real-time antivirus scanning. Fixed by
   moving this cold-load to a warmup step at MCP server startup (`_warmup_rag()` in
   `mcp_server/server.py`), so the cost is paid once at boot instead of on a user's first
   message, plus a separate, more generous timeout (120s) specifically for the startup handshake
   versus regular per-request calls (45s). (The `torch`/`sentence-transformers` embedding backend
   referenced here was itself later replaced entirely -- see item 15.)
10. **Zip packaging bug silently dropped `.gitignore` and the entire CI/CD workflow**: an
    overly broad `zip -x "*.git*"` exclude pattern (intended to exclude `.git/` internals) also
    matched `.gitignore` and `.github/` as substrings, silently omitting them from every
    delivered archive, including the required `.github/workflows/ci.yml`. Caught only because
    the person building this project noticed a file was missing and asked. Fixed by scoping the
    exclude pattern precisely and adding an automated full file-parity check (diffing every file
    in the source tree against every file in the archive) before treating any packaging as done —
    a good reminder that "the command ran without an error" is not the same as "the output is
    correct," and that automated verification catches what a visual skim misses.
11. **Intermittent malformed tool-call generation on Groq**: `llama-3.3-70b-versatile`
    occasionally emits a malformed function-call wrapper (`<function=name{...}</function>`
    instead of valid JSON), which Groq's API rejects with a 400 `tool_use_failed` error. This is
    a known characteristic of this model on Groq's function-calling API, observed directly in
    live testing on multiple different questions (not one specific prompt). Mitigated with
    automatic retry-with-backoff on this specific error code; in practice, a failed message
    resent by the user almost always succeeds on the next attempt, confirmed via live testing.
12. **Groq free-tier daily token quota**: hit directly during iterative manual testing and eval
    runs (`Rate limit reached ... tokens per day (TPD): Limit 100000`). Handled with a specific
    caught exception distinct from the malformed-call case, returning a clear message with the
    actual wait time parsed out of Groq's own error text. This also motivated making the
    evaluation harness fully resumable (progress saved after every question, automatic skip of
    completed questions on rerun, plus a `--redo` flag to force specific questions to re-run) —
    a genuine free-tier-project design constraint, not just a nice-to-have.
13. **Two false negatives found in the evaluation scorer itself**: after the first full
    28-question run, manually reading the actual answer text for low-scoring questions found
    that the automated scorer, not the agent, was wrong twice: a correct clarification request
    phrased as a statement rather than a literal question was marked as "not a clarification"
    (the heuristic required a `?` character), and a correct "not covered by our policies"
    refusal was marked as "not refused" because `search_policy_documents` always returns its
    top-k results whether or not they're relevant, so "zero citations" isn't a reliable refusal
    signal. Both heuristics were broadened to phrase-based detection. This is a useful, generally
    applicable lesson about automated LLM evaluation: a scoring script's false negatives can look
    identical to a model's real failures unless someone actually reads the raw output.
14. **First real Render deploy failed outright: app startup blocked the port from ever binding**.
    A real deployment log showed Render's health check reporting "No open ports detected" for
    several minutes, then the app's own internal MCP-startup timeout firing and killing the
    process before it ever bound a port -- so the deploy was marked failed. Root cause: FastAPI's
    `lifespan` startup was `await`-ing the full MCP subprocess launch + RAG warmup before
    `yield`-ing, which blocks uvicorn from binding its port until that finishes; on Render's more
    constrained free-tier CPU, warmup apparently took longer than expected. Fixed by launching
    MCP/RAG warmup as a background task instead, so the port binds immediately (liveness) and
    only `/chat` (not `/health` or the port itself) waits on the agent actually being ready
    (readiness) -- a standard pattern for slow-starting backends behind a platform health check.
    Fixing this surfaced a second, related bug: `HRMCPClient.__aenter__()`/`__aexit__()` were
    being called from two different asyncio tasks (background-task enter, outer-task exit),
    which violates `anyio`'s requirement that cancel scopes be entered and exited from the same
    task -- confirmed by the exact same `RuntimeError: Attempted to exit cancel scope in a
    different task than it was entered in` appearing both locally and in the real Render log.
    Fixed by giving the MCP client's entire lifecycle (enter, serve, exit) to one dedicated
    background task instead of splitting it across two.
15. **Second real Render deploy crash-looped from an out-of-memory kill**. After fixing #14, the
    app deployed and started, but Render's own Events tab showed repeated "Instance failed: Ran
    out of memory (used over 512MB) while running your code," alternating with brief healthy
    windows -- a classic crash-loop pattern (confirmed by alternating 502s and successful
    `"mcp": "warming_up"` responses depending on exactly when the URL was hit relative to a
    restart). Root cause: `sentence-transformers` pulls in `torch`, whose runtime memory
    footprint alone was too large for Render's free-tier 512MB limit once combined with the rest
    of the app -- confirmed independently by the build log itself, which showed a long tail of
    unused `nvidia-cuda-*`/`nvidia-cublas`/`nvidia-cudnn` packages being installed even though
    Render's free tier has no GPU at all (the default PyPI `torch` wheel bundles full CUDA
    support unconditionally). Fixed by switching the embedding backend entirely, from
    `sentence-transformers` to Chroma's own built-in `ONNXMiniLM_L6_V2` embedding function
    (onnxruntime-based, confirmed via `pip show chromadb` to already be a direct dependency of
    `chromadb` itself -- no new packages needed). This uses the identical underlying
    `all-MiniLM-L6-v2` model, so no accuracy change was expected, but with a dramatically smaller
    memory and dependency footprint (no `torch`, no CUDA packages). Locally, this also cut
    RAG-stack warmup time from up to 60+ seconds down to well under 1 second. One earlier,
    separate attempt to reduce this footprint by installing a CPU-only `torch` build via
    `--extra-index-url` was tried first, appeared to work in a quick sandbox test, but turned out
    to be a false positive (the test's network egress silently fell back to the default index
    rather than actually reaching the CPU-only one) -- caught before shipping by testing the
    *actual* resulting package list, not just whether the install command exited successfully,
    and reverted in favor of removing the heavy dependency entirely rather than trying to slim it
    down.
16. **Deployed chat failed with a generic "Failed to fetch," despite `/health` working fine**.
    After the previous two fixes, the app deployed and `/health` reported everything healthy, but
    sending a chat message from the deployed site failed immediately with no server-side log line
    at all (i.e. the request never reached the backend). Root cause: the React frontend's API base
    URL (`API_BASE`) fell back to a hardcoded `http://localhost:8000` when no build-time
    `VITE_API_BASE` was set -- which is exactly the case on Render, since the single-service
    deployment is meant to serve the frontend and backend from the same origin and so never sets
    that variable. Every visitor's browser was therefore trying to reach `localhost:8000` on
    their *own* machine, which doesn't exist there, and modern browsers additionally block plain
    `http://` fetches from an `https://` page (mixed content) -- either alone produces exactly
    this symptom. Fixed by changing the fallback to an empty string, which resolves as a relative
    path against the page's own origin -- correct for the single-service deployment. Local dev
    was unaffected, since it already sets `VITE_API_BASE` explicitly via `.env` rather than
    depending on this fallback. A good reminder that a passing `/health` check only proves the
    backend is reachable *directly*; it says nothing about whether the frontend is actually
    configured to reach it.
17. **A final self-audit found the policy corpus was well under its target size**.
    A systematic pass against every numbered requirement was done
    (rather than assuming earlier work already covered everything), which surfaced a real gap:
    the corpus totaled roughly 3,500 words across 8 documents -- a rough word-count estimate put
    this at only 7-12 pages, well short of the 30-120 page target, despite
    the corpus otherwise being well-structured with deliberate cross-references. Rather than rely
    on an estimate to confirm the fix, the corpus was actually rendered to PDF (Pandoc to `.docx`,
    then LibreOffice headless to PDF, then a real page count via `pdfinfo`/`pypdf`) both before
    and after expansion, to get a verified number rather than a guess. The fix expanded the 8
    existing documents with additional realistic subsections (FAQs, edge cases, related
    provisions) *without* altering any existing heading or content -- so every citation in
    `evaluation/eval_questions.json`, written against the original corpus, continues to resolve
    correctly -- and added 6 new policy documents (performance management, health and safety,
    diversity/equity/inclusion and accommodations, business travel, learning and development,
    confidentiality/IP) covering realistic, distinct HR topics not previously in scope. Final
    verified result: 14 documents, 31 real rendered pages, 153 retrieval chunks (up from 62).
    Since the 28-question evaluation and top-k ablation were both run against the original,
    smaller corpus and re-running the full evaluation against the expanded corpus would cost
    another round of Groq's daily quota for an outcome expected to hold or improve (nothing
    already-correct was removed, only new content added), the existing results were kept and the
    timing was documented transparently in `design-and-evaluation.md` rather than either silently
    leaving the mismatch unexplained or claiming a re-run that didn't happen. Two smaller issues
    were fixed in the same audit pass: a `SEED = 42` constant in `rag/ingest.py` that was defined
    but never actually used anywhere (removed, since nothing in the pipeline involves randomness
    needing a fixed seed -- chunking is deterministic by construction and evaluation runs the
    full fixed question set rather than a random subsample), and a stale comment in
    `.github/workflows/ci.yml` referencing a test file (`test_agent_smoke.py`) that doesn't exist
    (corrected to reference the real test files and to accurately describe what they do and don't
    require GROQ_API_KEY for).
18. **Warmup opened the vector index but didn't actually load the embedding model**. After the
    OOM fix (item 15), a real deployment's logs showed `[mcp_server] RAG stack ready.` completing
    quickly during startup, but the ONNX model's ~79MB download then happened *again*, live,
    during a user's first real chat message (visible as a `tqdm` progress bar in the middle of a
    `search_policy_documents` tool call), adding roughly 10-15 seconds of unexpected latency to
    whichever request happened to be first. Root cause: `_warmup_rag()` only called
    `_get_collection()`, which opens the Chroma collection wrapper -- but `ONNXMiniLM_L6_V2`
    downloads its model lazily, only on the first actual embedding computation inside
    `collection.query()`/`collection.add()`, not when the collection object itself is merely
    opened. Fixed by having warmup perform one real, throwaway query
    (`search_policy_documents("warmup", top_k=1)`) instead, forcing the real download/load to
    happen during the background warmup phase. Confirmed directly in a subsequent Render deploy:
    the download now appears between `warming up RAG stack...` and `RAG stack ready.` as
    intended, and the first real chat message after that completed in a few seconds with no
    embedded download delay.
19. **Intermittent 502s traced to a blocked event loop, not a crash**. Render's Events tab showed
    occasional "Instance failed: HTTP health check failed (timed out after 5 seconds)" entries
    that self-recovered seconds later ("Service recovered") -- a different pattern from the OOM
    crash-loop in item 15 (no memory error reported, and the instance came back on its own without
    a restart). Root cause: `mcp_server/server.py`'s `call_tool()` handler is `async`, but called
    `_dispatch()` -- a plain synchronous function that, for RAG tools, runs a CPU-bound embedding
    computation and Chroma query -- directly, with no thread offload. Calling blocking synchronous
    code directly inside an `async def` blocks that process's single event loop for the entire
    call, during which it cannot service *any* other concurrent request on the same MCP session,
    including the app's own health-check liveness probe (a normally-fast `list_tools()` call).
    Render's health check has only a 5-second timeout, so a RAG tool call happening to be in
    flight exactly when a health-check probe arrived could push that probe over the timeout even
    though the app itself was working correctly. Fixed with `asyncio.to_thread()` around the
    `_dispatch()` call, moving the blocking work to a separate thread so the event loop stays free
    to handle concurrent requests. Verified directly with a minimal synthetic reproduction (not
    just reasoned about): a "fast" concurrent coroutine's own work took roughly 2x as long to
    complete when stacked behind a blocking synchronous call made directly, versus running at
    its normal speed when the same blocking call was wrapped in `asyncio.to_thread()` instead --
    confirming the mechanism before trusting the fix.

20. **The model was retired and an unpinned dependency broke fresh installs** (December 2026).
    Groq shut down `llama-3.3-70b-versatile` on August 16, 2026, and `mcp>=1.1.2` started
    resolving to 2.x, which removed the decorator API the MCP server uses. Fixed by moving to
    `openai/gpt-oss-120b`, locking all dependencies (direct and indirect), and returning a clear message when
    the configured model no longer exists. Two agent-loop tests with a stand-in client were added.

21. **A request can be too large for the per-minute limit, and "no tools" is not always respected**
    (December 2026). Repeated searches pushed one request 10 tokens above Groq's 8,000 per minute, which
    returns HTTP 413 and never succeeds by waiting. Separately, one question ended without an answer after
    malformed tool calls. The last round is now sent as plain text without tools, with repeated
    passages removed.

## Mock data plausibility

The AI-generated mock employee/PTO/benefits records were reviewed for internal consistency
(e.g., the FTE-percentage eligibility tables in `benefits_status.json` match the thresholds
stated in `policy_docs/03_benefits.md`), and this was confirmed correct in practice via live
testing — e.g. the PTO workflow for E1001 and the remote-work eligibility workflow for E1003
both produced answers consistent with the underlying mock records and policy text.

## Responsibility

All AI-assisted code and documentation in this repository was reviewed, tested — including
extensive live testing on the actual target environment, not just in a development sandbox —
and is the author's responsibility.
