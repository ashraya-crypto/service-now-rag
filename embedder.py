"""
embedder.py — single source of truth for the embedding model.

Every script that touches the collection imports get_collection() from
here, so documents and queries are GUARANTEED to use the same model.

Prereq:  ollama pull nomic-embed-text   (and the Ollama app running)
"""

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import ollama

# nomic-embed-text was trained with "task prefixes": telling it whether
# the text is a document being stored or a query being searched
# measurably improves retrieval. We handle that transparently here.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

MODEL = "nomic-embed-text"
DB_PATH = "./chroma_db_nomic"      # NEW folder — never mix vector spaces
COLLECTION = "mydocs_nomic"        # 768-dim nomic vectors != 384-dim MiniLM


class OllamaEmbedder(EmbeddingFunction):
    """Adapter: Chroma calls this like a function; we forward to Ollama.
    (Implementing an interface by defining __call__ — think of it as a
    class with a single-method interface, like IFunc<List<string>, ...>)"""

    def __init__(self, prefix):
        self.prefix = prefix

    def __call__(self, input: Documents) -> Embeddings:
        # Batched call: one HTTP request for the whole list of texts
        response = ollama.embed(
            model=MODEL,
            input=[self.prefix + text for text in input],
        )
        return response["embeddings"]


def get_collection(for_ingest=False):
    """for_ingest=True -> document prefix; False -> query prefix."""
    prefix = DOC_PREFIX if for_ingest else QUERY_PREFIX
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_or_create_collection(
        COLLECTION,
        embedding_function=OllamaEmbedder(prefix),
    )