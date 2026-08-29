"""
eval.py — run the golden question set through the RAG pipeline and score it.

Metrics per question:
  retrieval_hit : did any retrieved passage come from an expected source file?
  keywords_ok   : do ALL expected keywords appear in the generated answer?
  refusal_ok    : did the system refuse exactly when it should (and only then)?
  PASS          : all applicable checks green.

Usage:
    python eval.py
Results print as a table and are saved to eval_runs/<timestamp>.json
so runs can be compared over time (before/after any change).
"""

import json
import time
import sys
from datetime import datetime
from pathlib import Path

# Importing from answer.py reuses the EXACT production pipeline —
# eval must test the real thing, not a copy of it.
from answer import answer
from answer import answer, REFUSAL_MARKERS
#REFUSAL_MARKER = "do not contain"          # substring of the exact refusal sentence
QUESTIONS_FILE = "eval_questions.json"
RUNS_DIR = Path("eval_runs")
GATE_THRESHOLD = 0.9    # minimum overall pass rate; below this, exit nonzero


def evaluate_one(item):
    """Run one question through the pipeline and score it."""
    start = time.time()
    text, passages = answer(item["question"])
    latency = time.time() - start

    answer_lower = text.lower()
    refused = any(marker in answer_lower for marker in REFUSAL_MARKERS)
    retrieved_sources = {Path(m["source"]).name for _, _, m in passages}

    result = {
        "id": item["id"],
        "question": item["question"],
        "answer": text,
        "retrieved_sources": sorted(retrieved_sources),
        "latency_sec": round(latency, 2),
        "refused": refused,
    }

    if item["should_refuse"]:
        # Only one thing matters: did it refuse?
        result["refusal_ok"] = refused
        result["retrieval_hit"] = None        # not applicable
        result["keywords_ok"] = None
        result["passed"] = refused
    else:
        result["refusal_ok"] = not refused    # refusing here is a failure
        result["retrieval_hit"] = any(
            src in retrieved_sources for src in item["expected_sources"]
        )
        result["keywords_ok"] = all(
            kw.lower() in answer_lower for kw in item["expected_keywords"]
        )
        result["passed"] = (
            result["refusal_ok"] and result["retrieval_hit"] and result["keywords_ok"]
        )

    return result


def mark(value):
    """True/False/None -> readable cell."""
    if value is None:
        return "  -  "
    return " ok  " if value else "FAIL "


def main():
    items = json.loads(Path(QUESTIONS_FILE).read_text())
    print(f"Running {len(items)} eval questions...\n")

    results = [evaluate_one(item) for item in items]

    # ---- scorecard table ----
    header = f"{'id':<28} {'retrieve':<9} {'keywords':<9} {'refusal':<9} {'PASS':<6} {'sec':<5}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['id']:<28} "
              f"{mark(r['retrieval_hit']):<9} "
              f"{mark(r['keywords_ok']):<9} "
              f"{mark(r['refusal_ok']):<9} "
              f"{'PASS' if r['passed'] else 'FAIL':<6} "
              f"{r['latency_sec']:<5}")

    # ---- summary ----
    answerable = [r for r in results if r["retrieval_hit"] is not None]
    refusals = [r for r in results if r["retrieval_hit"] is None]
    passed = sum(r["passed"] for r in results)

    def rate(hits, total):
        return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "n/a"

    print("\nSummary")
    print(f"  retrieval hit rate : "
          f"{rate(sum(r['retrieval_hit'] for r in answerable), len(answerable))}")
    print(f"  keyword pass rate  : "
          f"{rate(sum(r['keywords_ok'] for r in answerable), len(answerable))}")
    print(f"  refusal accuracy   : "
          f"{rate(sum(r['refusal_ok'] for r in results), len(results))}")
    print(f"  OVERALL            : {rate(passed, len(results))}")
    print(f"  mean latency       : "
          f"{sum(r['latency_sec'] for r in results) / len(results):.2f}s")

    # ---- persist the run for before/after comparisons ----
    RUNS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = RUNS_DIR / f"{stamp}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nFull results saved to {out_path}")

    # For failures, show what actually happened — the debugging starts here.
    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n--- Failure details ---")
        for r in failures:
            print(f"\n[{r['id']}] {r['question']}")
            print(f"  retrieved: {r['retrieved_sources']}")
            print(f"  answer: {r['answer'][:200]}")

    overall = passed / len(results) if results else 0.0
    if overall < GATE_THRESHOLD:
        print(f"\nQUALITY GATE FAILED: {overall:.0%} < {GATE_THRESHOLD:.0%}")
        return 1
    print(f"\nQuality gate passed: {overall:.0%} >= {GATE_THRESHOLD:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    if False:
        print(f"\n❌ QUALITY GATE FAILED: {overall:.0%} < {GATE_THRESHOLD:.0%}")
    print(f"\n✅ Quality gate passed: {overall:.0%} >= {GATE_THRESHOLD:.0%}")
