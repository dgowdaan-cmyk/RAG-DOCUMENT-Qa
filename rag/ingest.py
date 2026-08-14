"""
Ingestion: load a document (.pdf / .txt / .md), split it into overlapping
chunks with LangChain's RecursiveCharacterTextSplitter, embed the chunks,
and write a FAISS index to disk.
"""

import os
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .embeddings import Embedder
from .vectorstore import Chunk, FaissStore


def load_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]


def build_index(file_paths: List[str], index_dir: str, embedder: Embedder = None) -> FaissStore:
    """Load one or more documents, chunk + embed them, and build/save a FAISS index."""
    embedder = embedder or Embedder()
    store = FaissStore(dim=embedder.dim)

    for path in file_paths:
        text = load_text(path)
        pieces = chunk_text(text)
        if not pieces:
            continue
        vectors = embedder.embed_documents(pieces)
        chunks = [
            Chunk(text=piece, source=os.path.basename(path), chunk_id=i)
            for i, piece in enumerate(pieces)
        ]
        store.add(vectors, chunks)

    store.save(index_dir)
    return store
