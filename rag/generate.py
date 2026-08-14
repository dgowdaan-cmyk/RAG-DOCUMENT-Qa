"""
Retrieval-augmented answer generation.

Retrieves the top-k most relevant chunks for a query from the FAISS store,
then generates an answer either:
  - via an LLM API (Anthropic or OpenAI, if an API key is set), or
  - via a simple extractive fallback (no API key needed) that returns the
    most relevant passages directly, so the whole pipeline is runnable and
    demoable with zero external cost.
"""

import os
from dataclasses import dataclass
from typing import List

from .embeddings import Embedder
from .vectorstore import FaissStore, Chunk

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions using ONLY the provided "
    "context. If the answer isn't in the context, say you don't know based on "
    "the given document. Cite the source chunk numbers you used."
)


@dataclass
class RagAnswer:
    answer: str
    sources: List[Chunk]
    mode: str  # "llm" or "extractive"


def _build_context(chunks: List[Chunk]) -> str:
    return "\n\n".join(f"[Chunk {c.chunk_id} | {c.source}]\n{c.text}" for c in chunks)


def _generate_with_anthropic(query: str, context: str) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    message = client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
    )
    return message.content[0].text


def _generate_with_openai(query: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from env
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return resp.choices[0].message.content


def _extractive_fallback(query: str, chunks: List[Chunk]) -> str:
    lines = [
        "(No LLM API key set -- showing the most relevant passages directly.)",
        "",
    ]
    for c in chunks:
        lines.append(f"• From '{c.source}' (chunk {c.chunk_id}): {c.text}")
    return "\n".join(lines)


def answer_query(
    query: str,
    store: FaissStore,
    embedder: Embedder = None,
    k: int = 4,
) -> RagAnswer:
    embedder = embedder or Embedder()
    query_vector = embedder.embed_query(query)
    results = store.search(query_vector, k=k)
    chunks = [c for c, _score in results]
    context = _build_context(chunks)

    if os.environ.get("ANTHROPIC_API_KEY"):
        return RagAnswer(_generate_with_anthropic(query, context), chunks, "llm")
    if os.environ.get("OPENAI_API_KEY"):
        return RagAnswer(_generate_with_openai(query, context), chunks, "llm")

    return RagAnswer(_extractive_fallback(query, chunks), chunks, "extractive")
