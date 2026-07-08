"""
Ablation: retrieval top_k comparison.

Compares retrieval quality (does the correct doc_id show up in the top-k results?)
across k in {1, 3, 5, 8} using the RAG layer directly (no LLM calls needed, so this
is fast/cheap and deterministic given a fixed embedding model and seed corpus).

Run: python -m evaluation.ablation_topk
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.retrieve import search_policy_documents

EVAL_PATH = Path(__file__).resolve().parent / "eval_questions.json"
K_VALUES = [1, 3, 5, 8]


def main():
    with open(EVAL_PATH) as f:
        questions = json.load(f)

    grounded_qs = [q for q in questions if "expected_citations" in q]
    results = {k: {"hits": 0, "total": 0} for k in K_VALUES}

    for q in grounded_qs:
        expected = set(q["expected_citations"])
        for k in K_VALUES:
            hits = search_policy_documents(q["question"], top_k=k)
            retrieved_docs = {h["doc_id"] for h in hits}
            hit = bool(expected & retrieved_docs)
            results[k]["hits"] += int(hit)
            results[k]["total"] += 1

    print(f"Retrieval top-k ablation over {len(grounded_qs)} policy-grounded questions:\n")
    print(f"{'k':>4} | {'hit rate':>10}")
    print("-" * 18)
    summary = {}
    for k in K_VALUES:
        rate = results[k]["hits"] / results[k]["total"]
        summary[k] = round(rate, 3)
        print(f"{k:>4} | {rate:>10.1%}")

    out_path = Path(__file__).resolve().parent / "ablation_topk_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
