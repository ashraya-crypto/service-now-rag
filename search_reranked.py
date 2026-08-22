import chromadb
from pathlib import Path
from sentence_transformers import CrossEncoder

#client = chromadb.PersistentClient(path="./chromadb")
from embedder import get_collection
col = get_collection()        # query mode: nomic + "search_query: " prefix

# Downloads ~90MB on first run, then cached locally
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

question = input("Ask a question: ")

# STAGE 1 — recall: wide net with vector search
res = col.query(query_texts=[question], n_results=20)
docs = res["documents"][0]
metas = res["metadatas"][0]

# STAGE 2 — precision: score each (question, chunk) PAIR together
pairs = [(question, doc) for doc in docs]
scores = reranker.predict(pairs)            # higher = more relevant

# Sort by reranker score, descending
ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)

print("\n=== After reranking (cross-encoder score, higher = better) ===")
for score, doc, meta in ranked[:5]:
    name = Path(meta["source"]).name
    print(f"\n--- {name} (chunk {meta.get('chunk','?')}, score {score:.2f}) ---")
    print(doc[:300], "...")