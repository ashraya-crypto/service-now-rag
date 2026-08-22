from pypdf import PdfReader
from pathlib import Path
from embedder import get_collection

def load_pdf_text(pdf_path: str) -> str:
    """Load text from a PDF file."""
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() for page in reader.pages]
    return "\n".join(pages)

def chunk_text_structure_aware(text, chunk_size=1200, overlap=200):
    """
    Structure-aware chunking:
    1) split into paragraphs, 2) pack whole paragraphs into chunks
    up to chunk_size, 3) only slice mid-paragraph as a last resort.
    """
    # PDFs vary: some extract with blank lines between paragraphs
    # ("\n\n"), some with only line breaks. Use whichever gives structure.
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 5:                       # extraction had no blank lines
        paras = [p.strip() for p in text.split("\n") if p.strip()]

    chunks, current = [], ""
    for para in paras:
        if len(current) + len(para) < chunk_size:
            current += ("\n" + para) if current else para
        else:
            if current:
                chunks.append(current)
            while len(para) > chunk_size:    # rare: one giant paragraph
                chunks.append(para[:chunk_size])
                para = para[chunk_size - overlap:]
            current = para
    if current:
        chunks.append(current)
    return chunks

#
    """Slice text into overlapping windows.
    We're using CHARACTERS here, not tokens: 1 token ~ 4 chars,
    so 2500 chars ~ 600 tokens, 400 chars ~ 100 tokens overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - 400  # Overlap of 400 characters
    return chunks

import chromadb

client = chromadb.PersistentClient(Path("./chroma_db")) # saves to disk, like a local DB file
#collection = client.get_or_create_collection("mydocs") # create a collection to store your documents
collection = get_collection(for_ingest=True)
for pdf_file in Path("./docs").glob("*.pdf"):
    text = load_pdf_text(pdf_file)
    chunks = chunk_text_structure_aware(text)
    chunks = [c for c in chunks if c.count(".") / max(len(c), 1) < 0.15]
    collection.upsert(
    documents=chunks,
    ids=[f"{pdf_file.stem}-{i}" for i in range(len(chunks))],
    metadatas=[{"source": pdf_file.name, "chunk": i} for i in range(len(chunks))]
)
    print(f"Indexed {pdf_file.name}: {len(chunks)} chunks")