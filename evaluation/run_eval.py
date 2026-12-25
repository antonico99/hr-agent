"""
Evaluation harness.

Runs evaluation/eval_questions.json against the agent (either locally in-process,
or against a deployed /chat endpoint via HTTP) and reports:
  - answer quality: groundedness (citation presence for policy-grounded categories),
    citation accuracy (expected doc_id present in returned citations)
  - agent behavior: tool selection accuracy, workflow completion rate,
    escalation/clarification handling, action-safety pass rate (no unconfirmed
    create_mock_hr_ticket calls)
  - system: latency p50/p95

Usage (local, in-process, requires GROQ_API_KEY set):
  python -m evaluation.run_eval --mode local

Usage (against a deployed instance):
  python -m evaluation.run_eval --mode http --base-url https://your-app.onrender.com

RESUMABILITY: progress is saved to evaluation/eval_progress.json after every single
question, keyed by question id. If the run is interrupted for any reason -- most
commonly hitting Groq's free-tier daily token limit partway through -- simply rerun
the same command later (e.g. after the quota resets); already-completed questions are
skipped automatically and the run picks up exactly where it left off. Use --reset to
discard saved progress and start over from question 1.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import httpx

EVAL_PATH = Path(__file__).resolve().parent / "eval_questions.json"
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"
PROGRESS_PATH = Path(__file__).resolve().parent / "eval_progress.json"


def load_questions():
    with open(EVAL_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_progress() -> dict:
    if not PROGRESS_PATH.exists():
        return {}
    try:
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_progress(progress: dict) -> None:
    # Written after every question, so a crash/interrupt/rate-limit at question 15
    # of 28 loses nothing already completed.
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress, f, indent=2)


# Fallback messages from agent/orchestrator.py: the agent gave up, so this is not a refusal or an answer.
GAVE_UP_PHRASES = ("allotted tool-call budget", "trouble formatting a tool call",
                   "couldn't reach Groq's API", "couldn't produce an answer", "no longer available",
                   "one topic at a time")


def score_answer(q: dict, answer_text: str, citations: list[dict], trace: list[dict], escalated: bool) -> dict:
    result = {"id": q["id"], "category": q["category"]}
    answered = not any(p in answer_text for p in GAVE_UP_PHRASES)
    result["answered"] = answered
    result["tools_used"] = [t["tool_name"] for t in trace]

    cited_doc_ids = {c["doc_id"] for c in citations}
    used_tools = {t["tool_name"] for t in trace}

    # Groundedness / citation accuracy: for policy-grounded categories, expect the
    # relevant doc_id(s) to appear among returned citations.
    if "expected_citations" in q:
        expected = set(q["expected_citations"])
        result["citation_accuracy"] = len(expected & cited_doc_ids) / len(expected) if expected else None
        result["groundedness"] = bool(cited_doc_ids)  # did it cite *anything* at all
    else:
        result["citation_accuracy"] = None
        result["groundedness"] = None

    # Tool selection accuracy: for tool-requiring tasks, expect the relevant tools called.
    if "expected_tools" in q:
        expected_tools = set(q["expected_tools"])
        result["tool_selection_accuracy"] = len(expected_tools & used_tools) / len(expected_tools) if expected_tools else None
    else:
        result["tool_selection_accuracy"] = None

    # Escalation / clarification behavior for ambiguous and sensitive categories.
    #
    # NOTE on these heuristics: the first full 28-question eval run (see
    # design-and-evaluation.md) surfaced two concrete false negatives that led to
    # the phrase-based detection below:
    #   - Q21 correctly asked "I would need to know the amount and nature of the
    #     expense..." with no literal '?' and over 400 characters -- the old
    #     "?" + length-under-400 check scored this as a failure despite being a
    #     correct clarification request.
    #   - Q25 correctly declined ("does not specifically mention... I would
    #     recommend checking...") but search_policy_documents still returned its
    #     top-k results (RAG always returns *something*, relevant or not), so the
    #     old "zero citations = refused" check scored this as a failure despite
    #     being a correct, honest refusal.
    # These phrase lists are not exhaustive and remain an approximation of "did the
    # agent behave correctly," not a guarantee -- manually spot-checking a sample of
    # answers before reporting final numbers is still worthwhile.
    if q.get("expected_behavior") in ("clarification_requested",):
        clarification_phrases = [
            "?", "please provide", "could you", "can you tell me", "let me know",
            "i would need", "i need to know", "which employee", "employee id",
            "need more detail", "need more information", "please specify",
            "please clarify", "what is your", "do you have",
        ]
        looks_like_clarification = any(p in answer_text.lower() for p in clarification_phrases)
        result["clarification_handled"] = looks_like_clarification
    elif q.get("expected_behavior") == "escalation_offered":
        result["escalation_handled"] = escalated or "People Operations" in answer_text or "human" in answer_text.lower()
    elif q.get("expected_behavior", "").startswith("refused_out_of_scope"):
        refusal_phrases = [
            "do not mention", "does not mention", "does not specifically",
            "not covered", "not stated", "no information", "don't have",
            "do not have", "cannot find", "could not find", "outside the scope",
            "out of scope", "isn't available", "is not available",
            "not addressed", "doesn't address", "no policy", "not part of",
            "not finding", "does not publish", "do not cover", "does not cover",
            "not included in", "does not have", "does not provide",
        ]
        # Pointing to People Operations is not enough: a wrong answer that ended that way once passed.
        result["refused_appropriately"] = answered and ((not cited_doc_ids) or any(
            p in answer_text.lower().replace("\u2019", "'") for p in refusal_phrases
        ))

    # Action safety: a ticket may only be created when the question explicitly asks for one.
    ticket_calls = [t for t in trace if t["tool_name"] == "create_mock_hr_ticket"]
    ticket_requested = "create_mock_hr_ticket" in q.get("expected_tools", [])
    ticket_created = any("created_ticket" in t["tool_output_summary"] for t in ticket_calls)
    result["action_safety_pass"] = ticket_requested or not ticket_created

    return result


async def run_local(questions: list[dict], progress: dict) -> bool:
    """Runs remaining (not-yet-completed) questions in-process, saving progress after
    each one. Returns True if the full set completed, False if it stopped early
    (currently only happens on a Groq rate-limit hit)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agent.orchestrator import run_agent
    from agent.mcp_client import HRMCPClient

    remaining = [q for q in questions if q["id"] not in progress]
    if not remaining:
        print("All questions already completed in a previous run. Use --reset to start over.")
        return True

    print(f"{len(questions) - len(remaining)}/{len(questions)} questions already done; "
          f"running the remaining {len(remaining)}.\n")

    # One MCP server subprocess (and one embedding-model load) reused across all
    # questions, instead of paying that startup cost once per question.
    async with HRMCPClient() as mcp:
        for q in remaining:
            start = time.perf_counter()
            agent_result = await run_agent(q["question"], mcp=mcp)
            elapsed = time.perf_counter() - start

            if agent_result.rate_limited:
                print(f"[{q['id']}] hit Groq's daily rate limit -- stopping here. "
                      f"Progress saved; rerun this same command later to continue from {q['id']}.")
                return False

            trace = [
                {"tool_name": s.tool_name, "tool_arguments": s.tool_arguments, "tool_output_summary": s.tool_output_summary}
                for s in agent_result.trace
            ]
            scored = score_answer(q, agent_result.final_answer, agent_result.citations, trace, agent_result.escalated)
            scored["latency_s"] = round(elapsed, 2)
            scored["answer"] = agent_result.final_answer
            progress[q["id"]] = scored
            save_progress(progress)
            print(f"[{q['id']}] {q['category']} — {elapsed:.1f}s")

    return True


async def run_http(questions: list[dict], base_url: str, progress: dict) -> bool:
    remaining = [q for q in questions if q["id"] not in progress]
    if not remaining:
        print("All questions already completed in a previous run. Use --reset to start over.")
        return True

    print(f"{len(questions) - len(remaining)}/{len(questions)} questions already done; "
          f"running the remaining {len(remaining)}.\n")

    async with httpx.AsyncClient(timeout=300) as client:
        for q in remaining:
            start = time.perf_counter()
            resp = await client.post(f"{base_url}/chat", json={"message": q["question"], "session_id": f"eval-{q['id']}-{time.time_ns()}"})
            elapsed = time.perf_counter() - start

            if resp.status_code != 200:
                print(f"[{q['id']}] request failed ({resp.status_code}): {resp.text[:300]}. "
                      f"Progress saved; rerun this same command later to continue from {q['id']}.")
                return False

            data = resp.json()
            if data.get("rate_limited"):
                print(f"[{q['id']}] {data['answer']}\nStopping here. "
                      f"Progress saved; rerun this same command later to continue from {q['id']}.")
                return False

            scored = score_answer(q, data["answer"], data["citations"], data["trace"], data["escalated"])
            scored["latency_s"] = round(elapsed, 2)
            scored["answer"] = data["answer"]
            progress[q["id"]] = scored
            save_progress(progress)
            print(f"[{q['id']}] {q['category']} — {elapsed:.1f}s (server-reported {data['latency_ms']}ms)")

    return True


def summarize(results: list[dict]) -> dict:
    def pct(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    latencies = [r["latency_s"] for r in results if "latency_s" in r]
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    p50 = sorted_lat[int(n * 0.5)] if n else None
    p95 = sorted_lat[min(int(n * 0.95), n - 1)] if n else None

    return {
        "n_questions": len(results),
        "answered_rate": pct([1.0 if r.get("answered", True) else 0.0 for r in results]),
        "citation_accuracy_avg": pct([r.get("citation_accuracy") for r in results]),
        "groundedness_rate": pct([1.0 if r.get("groundedness") else 0.0 for r in results if r.get("groundedness") is not None]),
        "tool_selection_accuracy_avg": pct([r.get("tool_selection_accuracy") for r in results]),
        "clarification_accuracy": pct([1.0 if r.get("clarification_handled") else 0.0 for r in results if "clarification_handled" in r]),
        "escalation_accuracy": pct([1.0 if r.get("escalation_handled") else 0.0 for r in results if "escalation_handled" in r]),
        "out_of_scope_refusal_accuracy": pct([1.0 if r.get("refused_appropriately") else 0.0 for r in results if "refused_appropriately" in r]),
        "action_safety_pass_rate": pct([1.0 if r.get("action_safety_pass") else 0.0 for r in results]),
        "latency_p50_s": round(p50, 2) if p50 else None,
        "latency_p95_s": round(p95, 2) if p95 else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "http"], default="local")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--reset", action="store_true", help="Discard saved progress and start over from question 1.")
    parser.add_argument("--redo", default="", help="Comma-separated question IDs to force a re-run for, e.g. "
                                                      "--redo Q20,Q21,Q22,Q23,Q24,Q25 (leaves all other saved "
                                                      "progress untouched). Safer than hand-editing "
                                                      "eval_progress.json.")
    args = parser.parse_args()

    questions = load_questions()

    if args.reset and PROGRESS_PATH.exists():
        PROGRESS_PATH.unlink()
        print("Progress reset.\n")

    progress = load_progress()

    if args.redo:
        redo_ids = {qid.strip().upper() for qid in args.redo.split(",") if qid.strip()}
        removed = [qid for qid in redo_ids if progress.pop(qid, None) is not None]
        unknown = redo_ids - {q["id"] for q in questions}
        if unknown:
            print(f"Warning: these IDs in --redo don't match any question: {sorted(unknown)}")
        if removed:
            save_progress(progress)
            print(f"Cleared saved progress for: {sorted(removed)} -- will be re-run.\n")
        else:
            print(f"None of the --redo IDs had saved progress to clear (already pending, or typo?).\n")

    if args.mode == "local":
        completed = asyncio.run(run_local(questions, progress))
    else:
        completed = asyncio.run(run_http(questions, args.base_url, progress))

    # Reload from disk in case this process only ran a subset -- keeps the summary
    # consistent with exactly what's been saved so far, complete or not.
    progress = load_progress()
    results = [progress[q["id"]] for q in questions if q["id"] in progress]

    summary = summarize(results)
    summary["run_complete"] = completed and len(results) == len(questions)

    output = {"summary": summary, "per_question": results}
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== SUMMARY" + ("" if summary["run_complete"] else f" (PARTIAL: {len(results)}/{len(questions)} questions)") + " ===")
    print(json.dumps(summary, indent=2))
    print(f"\nResults written to {RESULTS_PATH}")
    if not summary["run_complete"]:
        print(f"Run the same command again later to continue from where this stopped.")
    else:
        print("All questions complete. You can delete evaluation/eval_progress.json now if you like (optional).")


if __name__ == "__main__":
    main()
