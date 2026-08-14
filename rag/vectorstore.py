"""
Thin FAISS vector store: stores chunk embeddings + their source text/metadata,
and supports saving/loading the index to disk so ingestion only has to
happen once per document set.
"""

import json
import os
import pickle
from dataclasses import dataclass
from typing import List, Tuple

import faiss
import numpy as np


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # cosine sim via normalized inner product
        self.chunks: List[Chunk] = []

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        return vectors / norms

    def add(self, vectors: np.ndarray, chunks: List[Chunk]):
        assert len(vectors) == len(chunks)
        vectors = self._normalize(vectors)
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int = 4) -> List[Tuple[Chunk, float]]:
        query_vector = self._normalize(query_vector.reshape(1, -1))
        scores, indices = self.index.search(query_vector, min(k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump({"dim": self.dim, "num_chunks": len(self.chunks)}, f)

    @classmethod
    def load(cls, path: str) -> "FaissStore":
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        store = cls(dim=meta["dim"])
        store.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            store.chunks = pickle.load(f)
        return store
