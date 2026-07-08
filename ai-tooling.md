# AI Tooling Disclosure

Per the project's plagiarism policy, this document describes how AI tools were used to build
this project and what worked well vs. what didn't.

## Tools used

- **Claude (Anthropic, in a chat/agentic coding session)**: used to scaffold the entire
  repository structure, write the policy corpus documents, mock structured datasets, the RAG
  ingestion/retrieval pipeline, the MCP server and its 7 tools, the agent orchestrator (Claude
  tool-use loop), the FastAPI backend, the React frontend, the evaluation harness and ablation
  script, the CI/CD workflow, and this documentation set.

## What worked well

- **Iterative build-and-verify in a sandboxed environment**: rather than writing all files
  blind, each core module was actually executed and tested as it was written — the heading-aware
  chunking logic was run against the real 8-document corpus, the MCP server was spun up as a
  real subprocess and driven through the actual stdio protocol (tool discovery + tool calls),
  and the FastAPI `/health` endpoint was hit with a real TestClient to confirm live MCP
  connectivity. This caught real bugs early (see below) rather than deferring bug discovery to
  a later manual test pass.
- **Generating the policy corpus with cross-references baked in**: asking for policy documents
  that deliberately reference each other (e.g., Remote Work policy pointing to Data Security and
  Equipment policies for workations) produced a corpus well-suited to the rubric's "at least one
  complex question requiring retrieval from multiple policy documents" requirement, rather than
  needing to retrofit cross-references afterward.
- **Test-driven correction of a real namespace bug**: naming the local MCP server package `mcp/`
  collided with the installed `mcp` pip SDK package that the server code imports from
  (`from mcp.server import Server`). This was caught immediately when a live import test failed,
  and fixed by renaming the local package to `mcp_server/`. This is exactly the kind of subtle
  bug that's easy to miss without actually running the code.

## What didn't work well / limitations of AI-assisted development here

- **Sandbox resource constraints**: the development sandbox had limited disk space, which made
  it impractical to install the full `sentence-transformers` + `torch` stack there to run a
  live end-to-end embedding + retrieval test. This was mitigated by (a) making the heavy ML
  imports lazy throughout the codebase (`rag/retrieve.py`, `rag/ingest.py`) so the pure parsing
  and tool-dispatch logic could still be exercised and unit-tested without the full stack, and
  (b) documenting that the full `python -m rag.ingest` run and live-LLM evaluation run need to
  happen in an environment with those dependencies installed (a local dev machine, or CI, both
  of which install from `requirements.txt`). This lazy-loading approach also turned into a
  genuine robustness improvement (RAG tool failures degrade gracefully instead of crashing the
  MCP server), which is now covered by tests.
- **No live LLM calls were made during this build session** (no API key was available in the
  sandbox), so the agent orchestrator's actual tool-selection behavior under a real Claude call,
  and the evaluation harness's live metrics, have not yet been run end-to-end at the time this
  document was drafted — see `design-and-evaluation.md` Section 5.2 for the placeholder metrics
  table that must be filled in with real numbers after running `evaluation/run_eval.py` with a
  valid `GROQ_API_KEY`, ideally locally before final submission.
- **Mock data plausibility**: the AI-generated mock employee/PTO/benefits records were reviewed
  for internal consistency (e.g., the FTE-percentage eligibility tables in `benefits_status.json`
  actually match the thresholds stated in `policy_docs/03_benefits.md`), but should be spot-checked
  once more before the demo recording to make sure the two required demo scenarios (PTO request
  for E1001, remote work eligibility for E1003) produce the intended talking points.

## Responsibility

All AI-assisted code and documentation in this repository was reviewed, tested, and is the
responsibility of the submitting student, per the project's plagiarism policy.
