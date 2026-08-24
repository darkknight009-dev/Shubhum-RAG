from pathlib import Path

import streamlit as st

from sqlite_valvebot.config import DEFAULT_DB_PATH


st.set_page_config(page_title="SQLite ValveBot", page_icon="valve", layout="wide")
st.title("SQLite ValveBot")
st.caption("Natural-language questions over the valve inspection database.")

with st.sidebar:
    st.header("Database")
    db_value = st.text_input("Database path", value=str(DEFAULT_DB_PATH))
    db_path = Path(db_value).expanduser().resolve()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

try:
    from sqlite_valvebot.database import database_counts

    @st.cache_data(ttl=60)
    def _counts(path: str) -> dict:
        return database_counts(Path(path))

    counts = _counts(str(db_path))
except (FileNotFoundError, OSError) as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    col1, col2 = st.columns(2)
    col1.metric("Reports", counts["reports"])
    col2.metric("Defects", counts["defects"])

with st.sidebar:
    st.divider()
    st.header("Upload PDF")
    uploaded_file = st.file_uploader(
        "Upload a valve inspection PDF",
        type=["pdf"],
        accept_multiple_files=False,
    )
    if uploaded_file and st.button("Process & Add to DB", use_container_width=True):
        from sqlite_valvebot.rag_service import process_pdf
        from sqlite_valvebot.vector_store import VectorStore, STORE_PATH

        with st.spinner("Extracting text via OCR..."):
            tmp_path = Path(f"/tmp/{uploaded_file.name}")
            tmp_path.write_bytes(uploaded_file.read())
            vector_store = VectorStore(persist_path=STORE_PATH)
            vector_store.load()
            try:
                result = process_pdf(tmp_path, db_path=db_path, vector_store=vector_store)
                st.success(f"Done — {result['records']} records added.")
            except Exception as exc:
                st.error(f"Error: {exc}")
            tmp_path.unlink(missing_ok=True)
        st.rerun()

    st.divider()
    if st.button("Process All PDFs in Project", use_container_width=True):
        from sqlite_valvebot.rag_service import process_all_pdfs

        project_root = Path(__file__).resolve().parents[2]
        with st.spinner("Processing all PDFs..."):
            result = process_all_pdfs(project_root, db_path=db_path)
        st.success(f"Extracted {result['total_records']} records.")
        if result["errors"]:
            for err in result["errors"]:
                st.warning(err)
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info(
        'Try asking: "Which valves have peeling defects on the outflow side?" '
        'or "Count defects by type."'
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sql"):
            with st.expander("SQL"):
                st.code(message["sql"], language="sql")
                st.json(message.get("parameters", []))
        if message.get("rag_sources"):
            with st.expander("Sources"):
                for src in message["rag_sources"]:
                    st.write(f"- {src.get('source_file', 'unknown')}")

question = st.chat_input("Ask about valves, tests, defects...")
if question:
    from sqlite_valvebot.chat_service import answer_database_question
    from sqlite_valvebot.query_guard import UnsafeQueryError

    history = [
        {"role": item["role"], "content": item["content"]}
        for item in st.session_state.messages[-8:]
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = answer_database_question(question, history, db_path=db_path)
                st.markdown(answer.text)
                if answer.plan:
                    with st.expander("SQL"):
                        st.code(answer.plan.sql, language="sql")
                        st.json(answer.plan.parameters)
                if answer.rag_sources:
                    with st.expander("Sources"):
                        for src in answer.rag_sources:
                            st.write(f"- {src.get('source_file', 'unknown')}")
                assistant_message = {
                    "role": "assistant",
                    "content": answer.text,
                    "sql": answer.plan.sql if answer.plan else None,
                    "parameters": answer.plan.parameters if answer.plan else None,
                    "rag_sources": answer.rag_sources,
                }
            except (UnsafeQueryError, RuntimeError, ValueError) as exc:
                st.error(str(exc))
                assistant_message = {
                    "role": "assistant",
                    "content": "Could not answer that question.",
                }

    st.session_state.messages.append(assistant_message)
