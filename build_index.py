"""
CLI: build a FAISS index from one or more documents.

Usage:
    python build_index.py sample_docs/rag_overview.txt
    python build_index.py path/to/file1.pdf path/to/file2.txt --index_dir my_index
"""

import argparse

from rag.ingest import build_index


def main():
    parser = argparse.ArgumentParser(description="Build a FAISS index from documents.")
    parser.add_argument("files", nargs="+", help="Path(s) to .pdf/.txt/.md files")
    parser.add_argument("--index_dir", default="index_store", help="Where to save the index")
    args = parser.parse_args()

    print(f"Ingesting {len(args.files)} file(s)...")
    store = build_index(args.files, args.index_dir)
    print(f"Done. Indexed {len(store.chunks)} chunks -> saved to '{args.index_dir}/'")


if __name__ == "__main__":
    main()
