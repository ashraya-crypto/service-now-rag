import chromadb

client = chromadb.PersistentClient(path="./chromadb")
collection = client.get_or_create_collection("mydocs")

question = input("Ask a question: ")
results = collection.query(query_texts=[question], n_results=3)

for doc, meta, dist in zip(results["documents"][0],
                           results["metadatas"][0],
                           results["distances"][0]):
    print(f"\n--- {meta['source']} (chunk {meta['chunk']}, distance {dist:.3f}) ---")
    print(doc[:300], "...")