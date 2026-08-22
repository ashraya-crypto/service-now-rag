import chromadb
from pathlib import Path

client = chromadb.PersistentClient(path="./chromadb")
col = client.get_or_create_collection("mydocs")

# 1) Does a definition chunk exist? Plain substring hunt (like .Contains):
data = col.get(include=["documents", "metadatas"])
for doc, meta in zip(data["documents"], data["metadatas"]):
    if "unplanned interruption" in doc.lower():
        print(f"DEFINITION LIVES IN: {meta['source']} chunk {meta['chunk']}")

# 2) Where does it RANK for your question? Widen the net:
res = col.query(query_texts=["what is an incident?"], n_results=15)
for rank, (meta, dist) in enumerate(zip(res["metadatas"][0], res["distances"][0]), 1):
    print(f"{rank:2d}. {Path(meta['source']).name} chunk {meta['chunk']}  ({dist:.3f})")