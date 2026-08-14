"""
CLI: ask a question against a previously built index.

Usage:
    python query.py "What is RAG?"
    python query.py "What is RAG?" --index_dir my_index --k 5
"""

import argparse

from rag.embeddings import Embedder
from rag.generate import answer_query
from rag.vectorstore import FaissStore


def main():
    parser = argparse.ArgumentParser(description="Query a FAISS index with RAG.")
    parser.add_argument("question", help="The question to ask")
    parser.add_argument("--index_dir", default="index_store", help="Index directory to load")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    store = FaissStore.load(args.index_dir)
    embedder = Embedder()
    result = answer_query(args.question, store, embedder, k=args.k)

    print(f"\nMode: {result.mode}")
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nRetrieved from: {[f'{c.source}#{c.chunk_id}' for c in result.sources]}")


if __name__ == "__main__":
    main()
