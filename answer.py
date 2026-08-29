"""
answer.py — RAG pipeline with Langfuse observability.

Every question now produces a trace: a tree recording retrieval output,
rerank scores, the exact prompt, the answer, token counts, and per-stage
timing. View at $LANGFUSE_HOST -> Tracing -> Traces.

Prereqs beyond the usual:
    pip install langfuse python-dotenv
    .env file with LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST
"""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

# Resolve .env relative to this file, so `python eval.py` and `python
# answer.py` behave the same regardless of the shell's current directory.
load_dotenv(Path(__file__).resolve().with_name(".env"))

import ollama
from sentence_transformers import CrossEncoder

# Langfuse is optional at runtime: the RAG pipeline should still be usable
# when the observability dependency has not been installed yet.
if os.getenv("LANGFUSE_PUBLIC_KEY"):
    from langfuse import observe, get_client
else:
    print(
        "Warning: LANGFUSE_PUBLIC_KEY is not set; tracing is disabled. "
        "Add it to the project .env file to enable tracing."
    )

    def observe(*_args, **_kwargs):
        def decorator(function):
            return function

        return decorator

    class _NoopClient:
        def update_current_generation(self, **_kwargs):
            pass

        def update_current_span(self, **_kwargs):
            pass

        def flush(self):
            pass

    _noop_client = _NoopClient()

    def get_client():
        return _noop_client

from embedder import get_collection

# ----------------------- configuration --------------------------
MODEL = "llama3.2:3b"
WIDE_NET = 20          # stage 1: how many chunks vector search recalls
TOP_K = 4              # stage 2: how many survive reranking into the prompt
SCORE_THRESHOLD = 0.0  # reranker score a chunk must beat to be used at all
# Phrasings that count as a refusal — shared by runtime scoring and eval.py
# so production telemetry and the quality gate judge refusals identically.
REFUSAL_MARKERS = [
    "do not contain", "does not contain", "no information about",
    "not mentioned in", "don't contain", "not found in the provided",
]

PROMPT_TEMPLATE = """You are a precise assistant answering questions about \
ServiceNow using ONLY the provided document excerpts.

Rules:
1. Use ONLY information from the excerpts below. No outside knowledge.
2. After every claim, cite its source in brackets, e.g. [1] or [1][3].
3. If the excerpts do not contain the answer, reply exactly:
   "The provided documents do not contain this information."
4. Be concise: 2-5 sentences.

Excerpts:
{context}

Question: {question}

Answer:"""

# ----------------------- pipeline setup -------------------------
col = get_collection()             # query mode: nomic + "search_query: " prefix
assert col.count() > 0, "Collection is EMPTY — did you run ingest.py?"
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@observe()
def retrieve_and_rerank(question):
    """Stage 1: wide vector recall. Stage 2: cross-encoder precision.
    The decorator records question in, passages + scores out, and timing."""
    res = col.query(query_texts=[question], n_results=WIDE_NET)
    docs, metas = res["documents"][0], res["metadatas"][0]

    scores = reranker.predict([(question, d) for d in docs])
    ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)

    return [
        (float(s), d, m) for s, d, m in ranked[:TOP_K] if s > SCORE_THRESHOLD
    ]


def build_context(passages):
    """Label each chunk [1], [2]... so the model can cite them."""
    blocks = []
    for i, (score, doc, meta) in enumerate(passages, start=1):
        name = Path(meta["source"]).name
        blocks.append(f"[{i}] (from {name}, chunk {meta.get('chunk', '?')})\n{doc}")
    return "\n\n".join(blocks)


@observe(as_type="generation")
def generate(prompt):
    """The LLM call, typed as a generation so Langfuse shows model
    metadata and token usage (Ollama reports real token counts)."""
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    get_client().update_current_generation(
        model=MODEL,
        usage_details={
            "input": response.get("prompt_eval_count", 0),
            "output": response.get("eval_count", 0),
        },
    )
    return response["message"]["content"]


@observe()
def answer(question):
    passages = retrieve_and_rerank(question)

    # Trace metadata: searchable facts about this request. These become
    # filterable fields in the UI — the seeds of next session's metrics.
    get_client().update_current_span(
        metadata={
            "passages_used": len(passages),
            "top_rerank_score": passages[0][0] if passages else None,
            "threshold_refusal": not passages,
        }
    )

    # Citation enforcement, part 1: refuse BEFORE generating if
    # retrieval found nothing trustworthy.
    if not passages:
        get_client().score_current_trace(
            name="answered", value=0.0, data_type="BOOLEAN",
        )
        return "The provided documents do not contain this information.", []

    prompt = PROMPT_TEMPLATE.format(
        context=build_context(passages), question=question
    )
    text = generate(prompt)
    # Self-scoring: cheap deterministic judgments, attached to this trace
    langfuse = get_client()
    refused = any(m in text.lower() for m in REFUSAL_MARKERS)   # reuse eval's marker list
    langfuse.score_current_trace(
        name="answered", value=0.0 if refused else 1.0, data_type="BOOLEAN",
    )
    if not refused:
        # split sentences, but DON'T split before a citation bracket —
        # "...maintained. [1]" must stay one sentence (negative lookahead)
        sentences = [
            s for s in re.split(r"(?<=[.!?])\s+(?!\[)", text) if len(s) > 20
        ]
        cited = sum(1 for s in sentences if re.search(r"\[\d+\]", s))
        langfuse.score_current_trace(
            name="citation_coverage",
            value=cited / len(sentences) if sentences else 0.0,
        )
    return text, passages


# ----------------------- interactive loop -----------------------
if __name__ == "__main__":
    print(f"RAG assistant ready (model: {MODEL}, traced). Ctrl+C to quit.\n")
    while True:
        question = input("Ask a question: ").strip()
        if not question:
            continue

        text, passages = answer(question)

        print("\n" + "=" * 60)
        print(text)
        print("=" * 60)
        print("\nSources used:")
        for i, (score, doc, meta) in enumerate(passages, start=1):
            name = Path(meta["source"]).name
            print(f"  [{i}] {name}, chunk {meta.get('chunk', '?')} "
                  f"(rerank score {score:.2f})")
        print()

        # CRITICAL: the SDK batches trace data in the background; a CLI
        # script can exit before the batch ships. flush() forces the send.
        get_client().flush()
