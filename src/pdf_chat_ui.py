from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from simple_chat import add_pdf, answer_question, get_store_info
from pdf_vector_store import STORE_PATH

st.set_page_config(page_title="PDF Chat", page_icon="doc", layout="wide")
st.title("PDF Chat")
st.caption("Upload PDFs and ask any question about them.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    if uploaded_file and st.button("Add to Knowledge Base", use_container_width=True, type="primary"):
        with st.spinner("Reading PDF and creating embeddings..."):
            tmp_path = Path(f"/tmp/{uploaded_file.name}")
            tmp_path.write_bytes(uploaded_file.read())
            try:
                result = add_pdf(tmp_path)
                st.success(f"Added {result['chunks_added']} chunks from {result['source_file']}")
            except Exception as exc:
                st.error(f"Error: {exc}")
            tmp_path.unlink(missing_ok=True)
        st.rerun()

    st.divider()

    st.header("Knowledge Base")
    try:
        info = get_store_info()
        if info["total_chunks"] > 0:
            st.metric("Text Chunks", info["total_chunks"])
            if info["sources"]:
                for src in info["sources"]:
                    st.write(f"- {src}")
        else:
            st.info("No PDFs loaded yet.")
    except Exception:
        st.info("No PDFs loaded yet.")

    if st.button("Clear Knowledge Base", use_container_width=True):
        if STORE_PATH.exists():
            STORE_PATH.unlink()
        st.session_state.messages = []
        st.rerun()

# ── Chat History ──────────────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Input ─────────────────────────────────────────────────────────────────────
if question := st.chat_input("Ask anything about your PDFs..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and thinking..."):
            try:
                answer = answer_question(question)
                st.markdown(answer)
                assistant_message = {"role": "assistant", "content": answer}
            except Exception as exc:
                st.error(f"Error: {exc}")
                assistant_message = {"role": "assistant", "content": f"Error: {exc}"}

    st.session_state.messages.append(assistant_message)
