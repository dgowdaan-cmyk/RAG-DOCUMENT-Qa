# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) system that lets you upload documents
(PDF/TXT/MD) and ask natural-language questions about them, with answers
grounded in the retrieved passages rather than the LLM's memorized
knowledge.

Runs fully locally by default — no API key required — using a local
embedding model + FAISS for retrieval. Plug in an Anthropic or OpenAI API
key to get LLM-generated answers instead of raw retrieved passages.

## Architecture

```
                 ┌─────────────────┐
  documents ───▶ │   Ingestion      │
 (pdf/txt/md)    │  - load          │
                 │  - chunk (LangChain text splitter, 500 chars / 80 overlap)
                 │  - embed (BAAI/bge-small-en-v1.5 via fastembed, local, 384-dim)
                 └────────┬─────────┘
                          ▼
                 ┌─────────────────┐
                 │  FAISS index     │  cosine similarity search
                 │  (IndexFlatIP)   │  over chunk embeddings
                 └────────┬─────────┘
                          ▼
   question ───▶ ┌─────────────────┐      ┌───────────────────┐
                 │  Retrieval       │ ───▶ │  Generation        │
                 │  top-k chunks    │      │  Anthropic/OpenAI  │
                 └─────────────────┘      │  or extractive     │
                                           │  fallback (no key) │
                                           └───────────────────┘
```

**Why these choices:**
- **Chunking with overlap** — keeps context from being severed at arbitrary
  boundaries; LangChain's `RecursiveCharacterTextSplitter` splits on
  paragraph/sentence boundaries first, falling back to smaller units only
  if needed.
- **Local embeddings (fastembed / bge-small)** — avoids embedding-API cost
  and lets the retrieval half of the pipeline run entirely offline.
- **FAISS `IndexFlatIP` on normalized vectors** — exact cosine-similarity
  search; simple and accurate for the small/medium document sets this
  project targets. (Swappable for an approximate index like HNSW if scaling
  to millions of vectors.)
- **Generation is provider-agnostic and optional** — the retrieval quality
  can be demoed and evaluated independently of whether you've paid for an
  LLM API key. If no key is set, the app returns the actual top-k retrieved
  passages so you can inspect retrieval quality directly.

## Project structure

```
rag-document-qa/
├── rag/
│   ├── embeddings.py    # local embedding model wrapper (fastembed)
│   ├── ingest.py        # load, chunk, embed, build index
│   ├── vectorstore.py   # FAISS index wrapper (add/search/save/load)
│   └── generate.py      # retrieval + LLM/extractive answer generation
├── app.py                # Streamlit web UI
├── build_index.py        # CLI: build an index from files
├── query.py               # CLI: ask a question against a built index
├── sample_docs/
│   └── rag_overview.txt  # sample doc so you can demo immediately
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/rag-document-qa.git
cd rag-document-qa
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the small embedding model (~130MB, one-time,
cached afterward) — this needs internet access to huggingface.co.

## Usage

### CLI

```bash
# 1. Build an index from a document
python build_index.py sample_docs/rag_overview.txt

# 2. Ask questions against it
python query.py "What is RAG and why does it help with hallucination?"
python query.py "What's the difference between RAG and fine-tuning?"
```

### Web UI

```bash
streamlit run app.py
```
Upload a document, click **Build index**, then ask questions. Optionally
paste an Anthropic or OpenAI API key in the sidebar to get generated
answers instead of raw retrieved passages.

## Enabling LLM-generated answers

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...
```
`rag/generate.py` checks for these automatically and calls the
corresponding API; if neither is set, it falls back to returning the
retrieved passages directly (still real end-to-end retrieval — just no
paid generation step).

## Possible extensions

- Swap `IndexFlatIP` for `IndexHNSWFlat` to scale past ~1M chunks
- Add re-ranking (e.g. a cross-encoder) after initial retrieval
- Add conversation memory for multi-turn follow-up questions
- Persist multiple named indexes and let the UI switch between them
- Add evaluation: a small QA set + retrieval-hit-rate / answer-quality metrics

## Tech stack

Python, LangChain (text splitting), FAISS (vector search), fastembed
(local ONNX-based embeddings, BAAI/bge-small-en-v1.5), Streamlit,
Anthropic/OpenAI APIs (optional).
