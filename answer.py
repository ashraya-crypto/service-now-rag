"""
answer.py — The complete Phase 1+2 RAG pipeline:
  retrieve (wide) -> rerank (precise) -> threshold (honest) -> generate (cited)

Prereqs:
    pip install chromadb sentence-transformers ollama
    ollama pull llama3.2:3b       (and Ollama app running)

Run:
    python answer.py
"""

from pathlib import Path

import chromadb
import ollama
from sentence_transformers import CrossEncoder

# ----------------------- configuration --------------------------
# These are your system's tuning knobs. In Phase 3 you'll move them
# to a versioned config file; for now, named constants at the top.
DB_PATH = "./chroma_db"
COLLECTION = "mydocs"
MODEL = "llama3.2:3b"
#MODEL = "gemma4:latest"
WIDE_NET = 20          # stage 1: how many chunks vector search recalls
TOP_K = 4              # stage 2: how many survive reranking into the prompt
SCORE_THRESHOLD = 0.0  # reranker score a chunk must beat to be used at all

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
#client = chromadb.PersistentClient(path=DB_PATH)
#col = client.get_or_create_collection(COLLECTION)
from embedder import get_collection
col = get_collection()        # query mode: nomic + "search_query: " prefix
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def retrieve_and_rerank(question):
    """Stage 1: wide vector recall. Stage 2: cross-encoder precision.
    Returns list of (score, text, meta), best first, above threshold."""
    res = col.query(query_texts=[question], n_results=WIDE_NET)
    docs, metas = res["documents"][0], res["metadatas"][0]

    scores = reranker.predict([(question, d) for d in docs])
    ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)

    return [(s, d, m) for s, d, m in ranked[:TOP_K] if s > SCORE_THRESHOLD]


def build_context(passages):
    """Label each chunk [1], [2]... so the model can cite them."""
    blocks = []
    for i, (score, doc, meta) in enumerate(passages, start=1):
        name = Path(meta["source"]).name
        blocks.append(f"[{i}] (from {name}, chunk {meta.get('chunk', '?')})\n{doc}")
    return "\n\n".join(blocks)


def answer(question):
    passages = retrieve_and_rerank(question)

    # Citation enforcement, part 1: refuse BEFORE generating if
    # retrieval found nothing trustworthy. The LLM never gets a
    # chance to hallucinate an answer from empty context.
    if not passages:
        return "The provided documents do not contain this information.", []

    prompt = PROMPT_TEMPLATE.format(
        context=build_context(passages), question=question
    )

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},  # deterministic: same input -> same output
    )
    return response["message"]["content"], passages


# ----------------------- interactive loop -----------------------
if __name__ == "__main__":
    print(f"RAG assistant ready (model: {MODEL}). Ctrl+C to quit.\n")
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