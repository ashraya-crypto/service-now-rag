"""
inspect_db.py — Look inside your ChromaDB vector store. (corrected version)

Fixes vs v1:
  - No crash when metadata lacks a 'chunk' key (uses .get, like TryGetValue)
  - Shows just the PDF filename instead of the full Windows path

Run from your rag-project folder (with .venv active):
    pip install matplotlib scikit-learn numpy
    python inspect_db.py
"""

from pathlib import Path

import chromadb
import numpy as np



def describe(meta):
    """Human-friendly label for a chunk: 'file.pdf (chunk 3)'.
    .get() returns a default instead of throwing when the key is missing."""
    name = Path(meta["source"]).name
    chunk = meta.get("chunk", "?")
    return f"{name} (chunk {chunk})"


# ---------------------------------------------------------------
# PART 1: Connect and see the raw contents
# ---------------------------------------------------------------
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("mydocs")
total = collection.count()
print(f"Collection 'mydocs' holds {total} chunks\n")

# Pull EVERYTHING back out, including the embeddings
# (By default .get() omits embeddings because they're bulky —
#  you must ask for them explicitly.)
data = collection.get(include=["documents", "metadatas", "embeddings"])

docs = data["documents"]              # list of chunk texts
metas = data["metadatas"]             # list of dicts, e.g. {"source": ...}
embs = np.array(data["embeddings"])   # 2D array: (num_chunks, num_dimensions)

print("=" * 60)
print("PART 1: What one stored record actually looks like")
print("=" * 60)
print(f"\nEmbedding matrix shape: {embs.shape}")
print(f"  -> {embs.shape[0]} chunks, each stored as {embs.shape[1]} floats\n")

print(f"Record 0 is: {describe(metas[0])}")
print(f"Record 0 text (first 150 chars):\n  {docs[0][:150]!r}\n")
print(f"Record 0 embedding (first 8 of {embs.shape[1]} numbers):")
print(f"  {np.round(embs[0][:8], 4).tolist()} ...")
print("\nThat list of floats IS the chunk, as far as search is concerned.")
print("The text is just stored alongside it so we can show it to humans.\n")

# ---------------------------------------------------------------
# PART 2: Similarity is literally geometry
# ---------------------------------------------------------------
print("=" * 60)
print("PART 2: Distance between chunks (cosine similarity)")
print("=" * 60)


def cosine_sim(a, b):
    """1.0 = identical direction, 0.0 = unrelated, negative = opposing."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# Compare chunk 0 against every other chunk, find its nearest neighbor
sims = [cosine_sim(embs[0], embs[i]) for i in range(len(embs))]
sims[0] = -1  # exclude itself
best = int(np.argmax(sims))

print(f"\nMost similar chunk to record 0 is record {best} "
      f"(cosine similarity {sims[best]:.3f})")
print(f"  Record 0 is from: {describe(metas[0])}")
print(f"  Record {best} is from: {describe(metas[best])}")
print(f"\n  Record {best} text (first 150 chars):\n  {docs[best][:150]!r}")
print("\nWhen you call collection.query(), Chroma is doing exactly this math —")
print("just optimized, and against your question's embedding instead.\n")

# ---------------------------------------------------------------
# PART 3: Draw the map — every chunk as a dot in 2D
# ---------------------------------------------------------------
print("=" * 60)
print("PART 3: Projecting the embedding space down to 2D...")
print("=" * 60)

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# PCA squashes 384 dimensions down to the 2 that preserve the most
# spread. It's lossy (like a shadow of a 3D object), but neighborhoods
# mostly survive: chunks about similar topics land near each other.
# We keep the fitted 'pca' object so a question can be projected with
# the SAME transform later.
pca = PCA(n_components=2).fit(embs)
coords = pca.transform(embs)

# One color per source PDF (filename only, so the legend is readable)
sources = [Path(m["source"]).name for m in metas]
unique_sources = sorted(set(sources))
color_map = {s: i for i, s in enumerate(unique_sources)}

fig, ax = plt.subplots(figsize=(11, 7))
scatter = ax.scatter(
    coords[:, 0], coords[:, 1],
    c=[color_map[s] for s in sources],
    cmap="tab10", s=36, alpha=0.75, edgecolors="none",
)

# Legend: one entry per PDF
handles = [
    plt.Line2D([], [], marker="o", linestyle="",
               color=scatter.cmap(scatter.norm(color_map[s])), label=s)
    for s in unique_sources
]
ax.legend(handles=handles, fontsize=8, loc="best")

# BONUS: embed a live question and plot it as a star, so you can
# see WHERE a query lands relative to your chunks.
question = input("\nType a question to plot on the map (or Enter to skip): ").strip()
if question:
    from chromadb.utils import embedding_functions
    ef = embedding_functions.DefaultEmbeddingFunction()  # same model Chroma used
    q_emb = np.array(ef([question]))
    q_2d = pca.transform(q_emb)  # reuse the SAME PCA fit as the chunks
    ax.scatter(q_2d[0, 0], q_2d[0, 1], marker="*", s=420,
               c="black", zorder=5)
    ax.annotate("YOUR QUESTION", (q_2d[0, 0], q_2d[0, 1]),
                textcoords="offset points", xytext=(10, 10), fontsize=9)

    # Also print the actual top-3 retrieval for comparison
    from chromadb.utils import embedding_functions as ef_module
    res = collection.query(query_texts=[question], n_results=3)
    print("\nTop-3 retrieved chunks for that question:")
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        print(f"  {describe(meta)}  (distance {dist:.3f})")

ax.set_title("Your document chunks in embedding space (PCA projection to 2D)")
ax.set_xlabel("PCA component 1")
ax.set_ylabel("PCA component 2")
plt.tight_layout()
plt.savefig("embedding_map.png", dpi=150)
print("\nSaved plot to embedding_map.png")
plt.show()