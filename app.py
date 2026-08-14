"""
Streamlit UI for the Document Q&A RAG system.

Run with:  streamlit run app.py
"""

import os
import tempfile

import streamlit as st

from rag.embeddings import Embedder
from rag.generate import answer_query
from rag.ingest import build_index
from rag.vectorstore import FaissStore

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄", layout="wide")

st.title("📄 RAG Document Q&A")
st.caption(
    "Upload a document, then ask questions about it. Retrieval runs locally "
    "(FAISS + BAAI/bge-small embeddings); answer generation uses an LLM API "
    "if a key is provided, otherwise falls back to showing the retrieved passages."
)

if "store" not in st.session_state:
    st.session_state.store = None
if "embedder" not in st.session_state:
    st.session_state.embedder = None

with st.sidebar:
    st.header("1. Upload document(s)")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or MD", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    st.header("2. (Optional) LLM API key")
    st.caption("Without a key, answers show the top retrieved passages directly.")
    api_provider = st.selectbox("Provider", ["None", "Anthropic", "OpenAI"])
    api_key = st.text_input("API key", type="password") if api_provider != "None" else None
    if api_key and api_provider == "Anthropic":
        os.environ["ANTHROPIC_API_KEY"] = api_key
    elif api_key and api_provider == "OpenAI":
        os.environ["OPENAI_API_KEY"] = api_key

    if st.button("Build index", type="primary", disabled=not uploaded_files):
        with st.spinner("Chunking + embedding documents..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                paths = []
                for uf in uploaded_files:
                    path = os.path.join(tmpdir, uf.name)
                    with open(path, "wb") as f:
                        f.write(uf.getbuffer())
                    paths.append(path)

                embedder = Embedder()
                index_dir = os.path.join(tempfile.gettempdir(), "rag_streamlit_index")
                store = build_index(paths, index_dir, embedder)
                st.session_state.store = store
                st.session_state.embedder = embedder
        st.success(f"Indexed {len(st.session_state.store.chunks)} chunks from {len(uploaded_files)} file(s).")

st.header("3. Ask a question")

if st.session_state.store is None:
    st.info("Upload document(s) and click 'Build index' in the sidebar to get started.")
else:
    question = st.text_input("Your question")
    k = st.slider("Chunks to retrieve", 1, 8, 4)

    if question:
        with st.spinner("Retrieving + generating answer..."):
            result = answer_query(question, st.session_state.store, st.session_state.embedder, k=k)

        st.subheader("Answer")
        if result.mode == "extractive":
            st.warning("No LLM API key set — showing retrieved passages directly.")
        st.write(result.answer)

        with st.expander(f"Retrieved {len(result.sources)} source chunks"):
            for c in result.sources:
                st.markdown(f"**{c.source} — chunk {c.chunk_id}**")
                st.text(c.text)
                st.divider()
