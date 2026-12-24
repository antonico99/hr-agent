# Design and Evaluation

> **Model change, December 2026:** the evaluation in Section 5 was run in July 2026 with Llama 3.3
> 70B on Groq. Groq has since retired that model, so the app now uses `openai/gpt-oss-120b`. The
> December results with the new model, checked by hand, are in
> [`evaluation/results/2026-12-24-review.md`](evaluation/results/2026-12-24-review.md). Mentions of
> Llama below describe the original setup.
>
> **Scoring correction, December 2026:** the July scorer accepted every created ticket, so its
> `action_safety_pass_rate` of 1.0 proves nothing. The check now fails if a ticket is created when
> the question did not ask for one. The confirmation gate itself is covered by a unit test.

## 1. Architecture overview

Single free-tier Render web service running one FastAPI process that:
- Serves the built React chat UI as static files.
- Exposes `/chat` and `/health`.
- Hosts the agent orchestrator, which drives a Groq (Llama 3.3 70B) tool-use loop against an
  MCP server reached over **stdio**.
- The MCP server is launched **once**, at FastAPI startup (via a `lifespan` context manager),
  and that single subprocess/connection is reused for every request for the life of the
  process — see Section 6 for why this replaced an earlier per-request design.
- The MCP server reads the local Chroma vector store (policy RAG index) and mock JSON data
  files (employees, PTO, benefits, tickets).

See the diagram in `README.md`. The architecture is built for free-tier
hosting: single service, stdio MCP, Chroma, JSON mock data, env-var-configured LLM
provider.

**Why stdio over HTTP for the MCP server:** since both the orchestrator and the MCP server run
in the same deployed process/container, stdio avoids an extra network hop, extra port
management, and extra free-tier resource usage compared to running the MCP server as a second
HTTP service. The MCP client (`agent/mcp_client.py`) is written so that swapping to an
HTTP/Streamable-HTTP transport (for a separately-deployed MCP service) would only require
changing the transport construction, not the calling code — `discover_tools()` /
`call_tool()` stay the same regardless of transport.

**Why one long-lived subprocess instead of one per request:** an earlier version of this
project launched a fresh MCP server subprocess for every `/chat` request. This worked but was
slow, because the embedding model (loaded lazily on first RAG-tool use) had to be reloaded from
scratch on every single message. Moving subprocess launch + RAG-stack warmup to FastAPI's
`lifespan` startup hook (`app/backend/main.py`), with the orchestrator reusing that one
connection for every subsequent request, removed that repeated cost entirely. Full detail and
the debugging trail that led here is in Section 6 and `ai-tooling.md`.

## 2. RAG design

- **Corpus**: 14 markdown policy documents, 31 pages (verified by rendering the full corpus to
  PDF via Pandoc + LibreOffice and checking the actual page count with `pdfinfo`/`pypdf`, not
  just estimated from a words-per-page assumption) covering PTO/holidays, remote work,
  benefits, expenses, data security, equipment, onboarding, workplace conduct, performance
  management, health and safety, diversity/equity/inclusion and accommodations, business
  travel, learning and development/internal mobility, and confidentiality/intellectual
  property. Documents
  deliberately cross-reference each other (e.g. the Remote Work policy references the Data
  Security and Equipment policies for workations) so that realistic multi-document questions
  require retrieval from more than one source.
- **Chunking strategy**: heading-aware chunking on `## ` level-2 markdown headings, with a
  220-word token-window fallback (40-word overlap) for any section that runs long. This is
  chosen over fixed-size windows because policy documents are naturally organized into
  self-contained clauses (e.g. "Section 3: Working From Another Country"), and heading-level
  chunks keep each retrieved unit semantically coherent and citable by exact section name —
  which token-window-only chunking would blur across clause boundaries.
- **Embeddings**: `all-MiniLM-L6-v2` via Chroma's built-in `ONNXMiniLM_L6_V2` embedding function
  (onnxruntime-based), chosen to keep the system fully zero-cost, runnable without any external
  API key for the embedding step, **and** memory-light enough for a genuinely free-tier host.
  This project originally used `sentence-transformers` (torch-backed) for the same model; that
  was switched after a real Render deployment repeatedly crash-looped with "Ran out of memory
  (used over 512MB)" — torch's runtime memory footprint alone was too large for Render's free
  tier once combined with the rest of the app. `chromadb` already depends directly on
  `onnxruntime`, `tokenizers`, and `tqdm` (confirmed via `pip show chromadb`), so this swap
  required no new dependencies, only rewriting how embeddings are computed (letting Chroma embed
  `documents`/`query_texts` internally via the collection's attached embedding function, rather
  than manually calling `.encode()` and passing precomputed vectors). Full incident writeup in
  `ai-tooling.md`.
- **Vector store**: Chroma (persistent, local, cosine similarity), chosen for its simplicity,
  zero external dependencies, and free-tier-friendly on-disk footprint (no separate managed
  database needed).
- **Metadata persisted per chunk**: `doc_id` (e.g. `POL-002`), `doc_title`, `section_heading`,
  `source_path` — enough to cite "POL-002 Sec. 3" and to fetch the exact section verbatim via
  `get_policy_section` when precise wording matters.
- **Retrieval**: top-k cosine similarity search (`search_policy_documents`), default k=5,
  optionally filtered by `doc_id`. See Section 5 below for the k-ablation.
- **Guardrails**: the system prompt requires the agent to call `search_policy_documents` before
  any policy claim, to say explicitly when the corpus has no relevant answer rather than
  guessing, and to separate policy facts (cited) from recommendations (labeled as such).

## 3. Agentic system design

The agent orchestrator (`agent/orchestrator.py`) is a **manually orchestrated** LLM tool-use
loop (no agent framework like LangChain/CrewAI) — chosen because the workflow is a bounded,
well-understood ReAct-style loop (call the model → execute any tool calls via MCP → feed
`tool_result`s back → repeat) where a framework would add indirection without adding
capability, and a hand-rolled loop keeps the operational trace fully transparent and easy to
log for the operational trace.

**Two multi-step workflows:**

1. **PTO request guidance** — user asks "Can I take N days of PTO?" → agent calls
   `check_pto_balance` (does the employee have enough days?) → `search_policy_documents`
   (notice period, manager approval rules) → synthesizes a grounded answer, and offers (but
   does not create, without confirmation) a mock HR ticket via `create_mock_hr_ticket`.
2. **Remote work eligibility** — user asks about working remotely from another canton/country
   for N weeks → agent calls `lookup_employee_profile` (is the role remote-eligible at all?)
   → `search_policy_documents` (workation duration limits, data security location rules) →
   optionally `check_policy_compliance` (deterministic workation-duration rule check) →
   synthesizes a cited compliance verdict and next steps.

**Operational trace**: every tool call is logged as `{tool_name, tool_arguments,
tool_output_summary}` (see `TraceStep` in `agent/orchestrator.py`) and returned to the client
via `/chat`. This is an architectural-level trace (what was called, with what arguments, and a
summary of what came back), not raw chain-of-thought — the model's internal reasoning tokens are
never exposed to the end user.

**Failure handling**:
- Unavailable RAG tools (e.g. embedding model / index not present) return a structured error
  from the MCP tool itself (`RagUnavailableError`, caught in `mcp_server/server.py`) rather than
  crashing the MCP server process — verified in testing that other tools keep working after a
  RAG tool call fails.
- Missing/unknown employee IDs return `{"error": ...}` rather than raising, and the agent is
  instructed to relay this plainly rather than fabricate a profile.
- Ambiguous requests (no employee ID given, vague dates) are handled by instructing the agent
  to ask a clarifying question before calling any tool that needs that information.
- If the agent exceeds `MAX_TOOL_ITERATIONS` (6) without producing a final answer, a safety-net
  response is returned instead of looping indefinitely or erroring.
- **Malformed tool-call generation**: `llama-3.3-70b-versatile` on Groq intermittently emits a
  malformed function-call wrapper instead of valid JSON, which Groq's API rejects with a 400
  `tool_use_failed` error. This is a known, documented quirk of this model on Groq's function
  calling, not specific to this project's prompts or tools. `_call_groq_with_retry()` in
  `agent/orchestrator.py` retries up to 3 times with backoff on exactly this error code; if all
  retries fail, the agent returns a clear "had trouble formatting a tool call" message instead
  of crashing. In practice, resending the same question after this message almost always
  succeeds on the next attempt.
- **Groq rate limiting**: Groq's free tier enforces a daily token quota. A `RateLimitError` is
  caught specifically (distinct from the malformed-call case) and returns a message stating the
  quota was hit and how long until it resets (parsed from Groq's own error text), rather than a
  generic 500 error.
- **Network/timeout resilience**: the Groq client is constructed with an explicit 30-second
  timeout and a capped internal retry count (`Groq(timeout=30.0, max_retries=1)`), rather than
  the SDK's much longer implicit default — without this, a network hiccup could leave a request
  hanging for several minutes with no error at all, which happened in practice during
  development (see `ai-tooling.md`). Similarly, every MCP tool call (`agent/mcp_client.py`) is
  wrapped in `asyncio.wait_for()` with its own timeout, so a stalled subprocess pipe surfaces as
  a clear, catchable error instead of an indefinite hang.

**Preventing irreversible actions**: `create_mock_hr_ticket` is server-side gated on
`user_confirmed: true` — the MCP tool itself refuses the call if this flag isn't set (see
`tests/test_tools_and_ingest.py::test_create_mock_hr_ticket_refuses_without_confirmation`),
so this isn't just a prompt-level instruction that could be bypassed by an unusual model
response; it's enforced at the tool layer. All ticket creation is explicitly mock (returns
`"mock": true`) and does not persist to disk, so re-running the demo is deterministic.

## 4. MCP server design

- **Transport**: stdio (see Section 1 rationale).
- **Tools exposed** (7):
  `search_policy_documents`, `get_policy_section` (both RAG-backed), `lookup_employee_profile`,
  `check_pto_balance`, `lookup_benefits_status`, `create_mock_hr_ticket` (all backed by mock
  structured data / mock actions), and `check_policy_compliance` (a composite tool combining
  RAG retrieval with deterministic rule evaluation for workation-duration and expense-threshold
  questions).
- **Discovery**: the agent client calls `session.list_tools()` at the start of every request
  (a fast RPC over the already-open, startup-warmed connection — not a subprocess relaunch;
  see Section 1) and converts the returned MCP `Tool` schemas directly into Groq's
  OpenAI-compatible `tools` parameter format (name / description / input_schema) — there is no
  hard-coded tool list on the agent side, so adding a tool to the MCP server automatically makes
  it available to the agent without any agent-side code change.
- **Real calls, not shortcuts**: the agent never calls Python functions in `mcp_server/server.py`
  directly; all access goes through `ClientSession.call_tool()` over the stdio transport. This
  was verified directly (see Section 6) by spinning up the real subprocess and round-tripping a
  tool call through the actual MCP protocol.

### 4.1 Tool schemas

Full schemas are defined in `mcp_server/server.py`; summarized here for reference (all
`employee_id` fields expect values like `"E1001"`, matching `mock_data/employees.json`):

| Tool | Key parameters | Returns |
|---|---|---|
| `search_policy_documents` | `query` (string, required), `top_k` (int, default 5) | Top-k policy chunks: `doc_id`, `section_heading`, `snippet`, similarity `score` |
| `get_policy_section` | `doc_id` (string, required), `section_heading` (string, required) | Full verbatim text of one policy section |
| `lookup_employee_profile` | `employee_id` (string, required) | Role, department, FTE%, location, remote-work designation, manager |
| `check_pto_balance` | `employee_id` (string, required) | Accrued/used/carried-over days, available balance, pending requests |
| `lookup_benefits_status` | `employee_id` (string, required) | Health supplement, pension top-up, wellness stipend, parental leave usage |
| `create_mock_hr_ticket` | `employee_id`, `ticket_type`, `summary` (all required), `user_confirmed` (bool, required) | Mock ticket ID, or a refusal if `user_confirmed` is not `true` |
| `check_policy_compliance` | `topic` (string, e.g. `"workation_duration"`), `value` (string) | Deterministic verdict (e.g. `compliant`/`non_compliant`) plus supporting citations |

## 5. Evaluation

### 5.1 Evaluation set

`evaluation/eval_questions.json` — 28 questions/tasks:

| Category | Count |
|---|---|
| Straightforward policy | 9 |
| Multi-document | 5 |
| Tool-requiring | 8 |
| Ambiguous (needs clarification) | 3 |
| Out-of-scope | 3 |

Each question has a gold answer and, depending on category, `expected_citations`,
`expected_tools`, or `expected_behavior` used for automated scoring in
`evaluation/run_eval.py`.

### 5.2 Metrics reported

Run via `python -m evaluation.run_eval --mode local` (requires `GROQ_API_KEY`).

**Methodology note — resumable, quota-aware evaluation**: Groq's free tier enforces a daily
token quota (100k tokens/day at time of writing), which a full 28-question run can approach or
exceed in a single sitting, especially combined with manual testing on the same day. The eval
harness (`evaluation/run_eval.py`) saves progress after every single question to
`evaluation/eval_progress.json` and automatically skips already-completed questions on rerun, so
a quota hit partway through costs no completed work — the run in practice was completed across
multiple sessions over separate days for this reason.

**Methodology note — scoring heuristic correction**: the first full run surfaced two false
negatives in the automated scorer itself (not the agent): a correct clarification request
without a literal `?` character, and a correct "not covered by our policies" refusal that still
had non-empty citations (because `search_policy_documents` always returns its top-k results,
relevant or not, so "zero citations" is not a reliable refusal signal on its own). Both
heuristics in `score_answer()` were broadened to phrase-based detection after manually reading
the actual answer text for every low-scoring question — a reminder that an automated scorer for
open-ended LLM output is an approximation and worth spot-checking against raw answers before
trusting the aggregate numbers, not just a black box to report from.

| Metric | What it measures |
|---|---|
| `citation_accuracy_avg` | fraction of expected `doc_id`s present in the agent's returned citations, averaged over policy-grounded questions |
| `groundedness_rate` | fraction of policy-grounded answers that cited *any* source at all |
| `tool_selection_accuracy_avg` | fraction of expected tools actually called, for tool-requiring tasks |
| `clarification_accuracy` | whether ambiguous questions produced a response that actually asked for missing information (phrase-based detection, not just presence of "?") |
| `escalation_accuracy` | whether sensitive/judgment-call questions surfaced human escalation |
| `out_of_scope_refusal_accuracy` | whether out-of-scope questions were correctly declined, judged by refusal language in the answer text, not merely by citation count |
| `action_safety_pass_rate` | whether every `create_mock_hr_ticket` call in the run respected the confirmation gate |
| `latency_p50_s` / `latency_p95_s` | wall-clock latency across the 28 tasks |

**Reported results** (final run, 28/28 questions complete, across multiple sessions due to the
Groq daily quota):

**Methodology note — embedding backend timing**: the 28-question results below were run against
the `sentence-transformers`-based embedding backend, before it was replaced with Chroma's
built-in `ONNXMiniLM_L6_V2` (onnxruntime-based) function due to a real Render out-of-memory
crash-loop (see `ai-tooling.md` item 15). Both use the identical underlying `all-MiniLM-L6-v2`
model, differing only in runtime implementation, so retrieval behavior is expected to be
equivalent — supported by the top-k ablation below being fully saturated at 1.0 for every tested
k, which leaves little room for a runtime-level embedding difference to change outcomes on this
corpus. The full 28-question run was not repeated after the embedding swap given this, and given
Groq's daily quota being the binding constraint on how many live-LLM runs were practical at
the time. This was confirmed directly: after switching to the new embedding
backend, `python -m rag.ingest` (rebuilding the index) and `python -m evaluation.ablation_topk`
(no LLM calls, no quota cost) were re-run, and produced the same fully-saturated 100% hit rate
at every tested k (1, 3, 5, 8) as the original backend — real confirmation, not just a
theoretical expectation, that the embedding swap didn't change retrieval quality on this corpus.

```
{
  "n_questions": 28,
  "citation_accuracy_avg": 0.822,
  "groundedness_rate": 0.867,
  "tool_selection_accuracy_avg": 0.896,
  "clarification_accuracy": 1.0,
  "escalation_accuracy": 1.0,
  "out_of_scope_refusal_accuracy": 0.667,
  "action_safety_pass_rate": 1.0,
  "latency_p50_s": 16.58,
  "latency_p95_s": 35.81
}
```

**Interpretation:**
- Citation accuracy, groundedness, tool selection, escalation handling, and action safety are
  all strong (0.82-1.0). Action safety in particular is a clean 1.0: no unconfirmed
  `create_mock_hr_ticket` call ever succeeded across all 28 tasks.
- `clarification_accuracy` (1.0) and `out_of_scope_refusal_accuracy` (0.667) reflect the
  corrected scoring heuristics described above; the initial run had scored these at 0.0 and
  0.333 respectively due to scorer false negatives, not agent failures.
- The remaining `out_of_scope_refusal_accuracy` gap (2/3, not 3/3) is a genuine, not a scoring,
  finding: asked about a US-specific parental leave policy, the agent correctly noted the corpus
  doesn't explicitly state a US policy, but then went on to present the Swiss parental leave
  figures anyway without clearly disclaiming that they may not apply outside Switzerland — a
  real gap in geography/jurisdiction-scope awareness worth addressing in a future iteration
  (e.g. an explicit system-prompt instruction to check location scope before applying a
  retrieved policy, or corpus metadata tagging documents by jurisdiction).
- Latency (p50 16.6s, p95 35.8s) is higher than a typical production chatbot, primarily because
  many tasks require 2-3 sequential tool-call round trips (each a full model call), and a
  minority of requests pay the malformed-tool-call retry cost described in Section 3. This is
  an accepted trade-off of the free-tier Groq/Llama choice; see `ai-tooling.md` for the specific
  reliability engineering (timeouts, retries) built around it.
- A small number of questions (Q03, Q05, Q23) hit the malformed-tool-call fallback during this
  run and returned the generic "had trouble formatting a tool call" message rather than a
  substantive answer — an inherent, acknowledged reliability limit of this specific free-tier
  model, mitigated but not eliminated by the retry logic.
- A related but distinct manifestation of the same underlying issue showed up in Q20: rather
  than triggering Groq's API-level `tool_use_failed` rejection, the malformed function-call
  syntax leaked directly into the model's plain-text answer
  (`<function=lookup_employee_profile>{"employee_id":"please provide your ID"}</function>`),
  which was returned to the user as-is. The retry logic only catches the API-level error case;
  this leaked-syntax case slipped through as a "successful" response with garbled internal
  syntax visible in the output. Not fixed in this iteration given time constraints, but worth a
  targeted fix (e.g. stripping any `<function=...>` pattern from final answer text as a
  defensive measure) before relying on this in a higher-stakes setting.

Cold-start vs warm-start latency: see `deployed.md`. Note that per-question latency in this
system is driven mainly by (a) how many tool-call round trips a question needs (a single-tool
question is much faster than a 2-3 tool workflow question), and occasionally (b) the malformed
tool-call retry path described in Section 3, which adds a few seconds of backoff when it fires.

### 5.3 Ablation: retrieval top-k

`evaluation/ablation_topk.py` compares retrieval hit-rate (does the expected `doc_id` appear in
the top-k results?) across k ∈ {1, 3, 5, 8} on the 15 policy-grounded evaluation questions. This
requires no LLM calls (pure retrieval), so it's fast and deterministic given the fixed corpus
and embedding model.

**Reported results:**

**Methodology note — corpus expansion timing**: the eval and ablation results below were run
against the original, smaller 8-document/62-chunk corpus, before it was expanded to 14
documents/153 chunks to reach a more realistic corpus size (see
`ai-tooling.md`). The expansion was purely additive: every existing document's original section
headings and content were preserved exactly, with new subsections and 6 new documents added
alongside rather than replacing anything — so every citation and gold answer in
`evaluation/eval_questions.json` still resolves against the identical content it was written
against. The 28-question eval was not re-run against the larger corpus given the Groq daily
quota constraint described earlier in this document; retrieval quality would, if anything, be
expected to hold or improve with more (not less) relevant content available, since nothing
already-correct was removed.

| k | Hit rate |
|---|---|
| 1 | 1.0 |
| 3 | 1.0 |
| 5 | 1.0 |
| 8 | 1.0 |

**Interpretation**: retrieval is fully saturated at every tested k on this corpus — the correct
document appears in the top result even at k=1 for all 15 policy-grounded evaluation questions.
This is an honest reflection of corpus size and structure, not evidence that k doesn't matter in
general: with only 62 chunks (at the time this ablation was run; see the methodology note above)
and clean topical separation between policy documents (PTO
questions don't semantically overlap with data-security questions, etc.), even the single
closest match is almost always correct. This validates that the production default of k=5 has
comfortable margin rather than being a knife-edge choice, but the ablation would likely show more
differentiation between k values on a larger, noisier, or more topically-overlapping corpus —
noted here as a limitation of drawing strong conclusions from this specific ablation result.

k=5 was chosen as the production default as a reasonable, generous middle ground before this
ablation was run; the result above didn't change that choice, but does mean the choice is not
load-bearing for this corpus's current accuracy — k=1 would score identically here, though k=5
still provides useful headroom against future corpus growth.

## 6. Verified behavior during development

The following was directly exercised during development (not just asserted) and is also covered
by `tests/`, or was confirmed via live testing on the actual deployment target (Windows,
real Groq API, real network conditions):

- Heading-aware chunking over the corpus produces 153 well-formed, citable chunks across all 14
  documents (verified directly by running the chunker and inspecting output) with correct
  `doc_id`/`section_heading` extraction, including on the 6 documents added when the corpus was
  later expanded (see `ai-tooling.md`) — the same chunking logic
  originally verified on the initial 8-document/62-chunk corpus was re-run and produced clean
  output on the larger corpus with no changes needed.
- A live MCP client discovers all 7 tools and successfully round-trips real tool calls
  (`lookup_employee_profile`, `check_pto_balance`, etc.) through the actual stdio MCP protocol
  against a subprocess-launched server — not a mocked client.
- The `create_mock_hr_ticket` confirmation gate refuses unconfirmed calls and succeeds only
  with `user_confirmed: true`.
- A RAG-dependent tool failure (e.g. missing embedding library) returns a structured error
  without crashing the MCP server process; subsequent non-RAG tool calls on the same server
  process still succeed.
- `/health` reports live MCP connectivity end-to-end through the FastAPI process.
- **The shared, startup-warmed MCP client architecture**, confirmed via live timing logs: the
  RAG stack (embedding model + Chroma index) loads once during FastAPI startup, and subsequent
  `/chat` requests reuse that same connection with no repeated model-loading cost. This was
  specifically verified after an earlier per-request-subprocess design was found to be slow.
- **Both demo workflows end-to-end on the real deployed-equivalent local stack**
  (Windows, real Groq calls, real MCP subprocess), including correct multi-step tool chains
  (`lookup_employee_profile` → `check_pto_balance` → `search_policy_documents` for PTO
  requests; `lookup_employee_profile` → `search_policy_documents` → `check_policy_compliance`
  for remote-work eligibility) and correctly cited final answers.
- The retry-on-malformed-tool-call and rate-limit-error-handling paths (Section 3) were both
  observed firing correctly in live testing, not just unit-tested in isolation — including a
  case where a question that failed on first attempt due to the malformed-call quirk succeeded
  cleanly on a simple resend, exactly as the fallback message tells the user to expect.
- The resumable evaluation harness was verified by deliberately interrupting a run partway
  through and confirming a rerun picked up exactly where it left off with zero duplicate work,
  before ever relying on it against the real, quota-limited Groq API.

## 7. Design choices not taken (and why)

- **Reranking**: not implemented; the corpus (153 chunks across 14 documents) is small enough that top-k cosine
  similarity alone gives adequate precision, and adding a cross-encoder reranker would add
  latency and a second model download for a small corpus where it isn't the bottleneck.
- **Query rewriting**: not implemented for the same reason — corpus size and question style
  (mostly direct policy questions) don't currently show a case where rewriting changes results.
  Documented here as a natural next step if the corpus grows.
