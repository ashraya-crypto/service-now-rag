# ServiceNow Docs RAG — a production-style retrieval pipeline, built and measured

A local, fully offline retrieval-augmented generation (RAG) system that answers
questions about ServiceNow ITSM documentation **with citations to the exact source
chunk**, and **refuses to answer** when the retrieved evidence doesn't support a
response. Every architectural decision in this repo was made by measuring a failure,
not by following a tutorial — the experiment log lives in
[`rag_project_notes.md`](rag_project_notes.md).

**Stack:** Python · ChromaDB · nomic-embed-text + Llama 3.2 (local, via Ollama) ·
cross-encoder reranking (sentence-transformers) · golden-set evaluation gated in CI
(GitHub Actions).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion [offline ingestion]
        A[PDF corpus] --> B[Structure-aware chunker<br/>paragraph packing + junk filter]
        B --> C[nomic-embed-text<br/>768-dim, task prefixes]
        C --> D[(ChromaDB)]
    end
    subgraph Query [query time]
        Q[Question] --> E[Vector retrieval<br/>wide net: top 20]
        D --> E
        E --> F[Cross-encoder rerank<br/>ms-marco-MiniLM · top 4 + threshold]
        F --> G[Llama 3.2 3B, temp 0<br/>grounded prompt, per-claim citations]
        G --> H[Cited answer<br/>or explicit refusal]
    end
```

Two independent guards against hallucination:
1. **Pre-generation:** if no chunk clears the reranker score threshold, the system
   refuses *without calling the LLM*.
2. **In-prompt:** generation is restricted to labeled excerpts `[1]..[n]`, every claim
   must carry a citation, and an exact refusal sentence is mandated when the excerpts
   don't contain the answer.

The whole pipeline runs air-gapped after model download: embeddings, reranker, and
generator are all local. Same programming model as cloud APIs, zero data egress.

## Results (golden eval set, 10 questions)

Evaluation checks three orthogonal things per question — did retrieval surface an
expected source, does the answer contain required key phrases, and did the system
refuse exactly when it should. Full harness in [`eval.py`](eval.py), questions in
[`eval_questions.json`](eval_questions.json). Controlled A/B, one variable changed:

| Metric | all-MiniLM-L6-v2 (384-dim) | nomic-embed-text (768-dim) |
|---|---|---|
| Overall pass | 9/10 | **10/10** |
| Retrieval hit rate | 8/8 | 8/8 |
| Keyword (answer) checks | 7/8 | **8/8** |
| Refusal accuracy | 10/10 | 10/10 |

Selected findings from the experiment log:

- **The reranker masks embedder weakness.** A definition chunk that never entered the
  weaker embedder's top-15 still mostly didn't hurt end-to-end scores — the
  retrieve-wide → rerank-narrow funnel's second stage compensated for the first.
  Component benchmarks and end-to-end evals disagree for structural reasons.
- **Component superiority ≠ per-question superiority.** The globally better embedder
  produced the canonical answer on the definition question, but the weaker one
  produced a more practical answer on a paraphrase probe — different embedders fill
  the context window differently. In-domain eval sets, not leaderboards, decide.
- **Latency reveals control flow.** The two refusal questions refused at different
  layers, visible purely in timing: ~3s (threshold refusal, LLM never invoked) vs
  ~15s (prompt-layer refusal).

## Quality gate in CI

Every push and pull request re-ingests the corpus from scratch on a clean runner and
runs the full eval set ([workflow](.github/workflows/quality-gate.yml)). If the overall
pass rate drops below the threshold, `eval.py` exits nonzero and the build fails —
prompt and retrieval-config changes are gated exactly like code changes, because they
change system behavior exactly like code changes.

## Run it yourself

Prereqs: Python 3.11+, [Ollama](https://ollama.com).

```bash
git clone https://github.com/<you>/servicenow-rag && cd servicenow-rag
python -m venv .venv && .venv\Scripts\activate      # Windows (use source .venv/bin/activate on mac/linux)
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull llama3.2:3b

python ingest.py        # build the vector index from docs/
python answer.py        # ask questions interactively
python eval.py          # run the golden set + quality gate
python inspect_db.py    # look inside the vector store (embeddings, similarity, 2D map)
```

## Repo map

| File | What it is |
|---|---|
| `ingest.py` | PDF → structure-aware chunks → embeddings → ChromaDB (idempotent upsert) |
| `embedder.py` | Single source of truth for the embedding model + task prefixes |
| `answer.py` | Retrieve → rerank → threshold → cited generation / refusal |
| `eval.py` + `eval_questions.json` | Golden-set harness; exits nonzero below threshold |
| `inspect_db.py` | Vector-store forensics: raw embeddings, cosine math, PCA map |
| `rag_project_notes.md` | Full experiment log, debugging war stories, concepts |

## Honest limitations & roadmap

- ~27s mean latency per question (CPU inference, 3B model) — fine for an eval harness,
  not for interactive use; latency decomposition is planned work.
- Keyword matching is a crude faithfulness proxy; RAGAS-style LLM-judged faithfulness
  is the upgrade path. Known metric debt: citation-format discipline check, stricter
  refusal matcher.
- Next: BM25 hybrid retrieval (measured, like everything else), tracing/observability
  (Langfuse), P50/P95 latency and cost-per-request tracking.

Corpus: public ServiceNow ITSM documentation from university and government sources
(see `docs/`). Built as project 1 of a 5-project AI engineering series.
