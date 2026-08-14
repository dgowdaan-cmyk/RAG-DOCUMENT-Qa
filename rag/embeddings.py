"""
Embedding model wrapper.

Uses fastembed (ONNX runtime under the hood) to generate dense vector
embeddings locally -- no API key and no GPU required. Model:
BAAI/bge-small-en-v1.5 (384-dim), a strong small retrieval model.
"""

from typing import List
import numpy as np
from fastembed import TextEmbedding


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dim = 384  # bge-small output dimension

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of document chunks."""
        vectors = list(self._model.embed(texts))
        return np.array(vectors, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query string."""
        # bge models recommend a query prefix for asymmetric search
        prefixed = f"query: {text}"
        vector = list(self._model.query_embed(prefixed))[0]
        return np.array(vector, dtype="float32")
