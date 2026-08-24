from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from openai import OpenAI

from pdf_vector_store import PDFStore, STORE_PATH, XKIRO_BASE_URL, XKIRO_MODEL


def _get_llm_client() -> OpenAI:
    key = os.getenv("XKIRO_API_KEY")
    return OpenAI(api_key=key, base_url=XKIRO_BASE_URL, timeout=120.0)


def answer_question(question: str, pdf_store: PDFStore | None = None) -> str:
    """Answer a question using the PDF store."""
    if pdf_store is None:
        pdf_store = PDFStore(persist_path=STORE_PATH)
        pdf_store.load()

    if pdf_store.count() == 0:
        return "No PDFs have been loaded. Please upload a PDF first."

    search_results = pdf_store.search(question, k=5)

    context_parts = []
    sources = set()
    for i, r in enumerate(search_results, 1):
        context_parts.append(f"[Source {i}] (relevance: {r['score']:.2f})\n{r['chunk']}")
        sources.add(r["metadata"]["source_file"])

    context = "\n\n".join(context_parts)

    client = _get_llm_client()

    response = client.chat.completions.create(
        model=XKIRO_MODEL,
        max_tokens=4096,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert on valve inspection reports. Answer the user's question "
                    "using ONLY the provided context from the inspection documents. Be specific, "
                    "accurate, and cite details like valve serial numbers, test results, defect "
                    "types, and source files. If the context doesn't contain enough information, "
                    "say so clearly. Never make up information."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context from inspection reports:\n\n{context}\n\n"
                    f"Question: {question}\n\n"
                    f"Answer:"
                ),
            },
        ],
    )

    text = response.choices[0].message.content
    sources_text = f"\n\n*Sources: {', '.join(sources)}*" if sources else ""
    return (text.strip() if text else "No answer generated.") + sources_text


def add_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """Add a PDF to the store and return stats."""
    pdf_store = PDFStore(persist_path=STORE_PATH)
    pdf_store.load()

    num_chunks = pdf_store.add_pdf(pdf_path)

    return {
        "source_file": Path(pdf_path).name,
        "chunks_added": num_chunks,
        "total_chunks": pdf_store.count(),
    }


def get_store_info() -> dict[str, Any]:
    """Get info about the current store."""
    pdf_store = PDFStore(persist_path=STORE_PATH)
    pdf_store.load()
    return {
        "total_chunks": pdf_store.count(),
        "sources": list(set(m["source_file"] for m in pdf_store.metadatas)),
    }
