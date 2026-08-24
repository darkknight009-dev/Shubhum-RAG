from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
from openai import OpenAI

from sqlite_valvebot.config import DEFAULT_DB_PATH
from sqlite_valvebot.pdf_extractor import extract_from_pdf, extract_all_pdfs
from sqlite_valvebot.vector_store import VectorStore, STORE_PATH

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


@dataclass(frozen=True)
class RAGAnswer:
    text: str
    sources: list[dict[str, Any]]


def _create_anthropic_client() -> anthropic.Anthropic | None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        return anthropic.Anthropic(api_key=api_key)
    return None


def _create_nvidia_client() -> OpenAI | None:
    api_key = os.getenv("NVIDIA_API_KEY")
    if api_key:
        return OpenAI(api_key=api_key, base_url=NVIDIA_BASE_URL, timeout=30.0)
    return None


def process_pdf(
    pdf_path: str | Path,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    vector_store: VectorStore | None = None,
) -> dict[str, Any]:
    from sqlite_valvebot.importer import import_extractions

    records = extract_from_pdf(pdf_path)
    if not records:
        return {"status": "no_data", "records": 0}

    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        tmp.write(json.dumps({"reports": records}))
        tmp_path = tmp.name
    result = import_extractions(tmp_path, db_path=db_path)
    os.unlink(tmp_path)

    if vector_store is None:
        vector_store = VectorStore(persist_path=STORE_PATH)
        vector_store.load()
    vector_store.add_records(records)

    return {"status": "ok", "records": len(records), "import": result}


def process_all_pdfs(
    pdf_dir: str | Path,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    from sqlite_valvebot.importer import import_extractions

    pdf_dir = Path(pdf_dir).expanduser().resolve()
    results = extract_all_pdfs(pdf_dir)
    records = results["records"]

    if records:
        import tempfile
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as tmp:
            tmp.write(json.dumps({"reports": records}))
            tmp_path = tmp.name
        import_result = import_extractions(tmp_path, db_path=db_path)
        os.unlink(tmp_path)
    else:
        import_result = {"reports_imported": 0}

    vector_store = VectorStore(persist_path=STORE_PATH)
    vector_store.load()
    vector_store.add_records(records)

    return {
        "total_records": results["total_records"],
        "errors": results["errors"],
        "import": import_result,
    }


def answer_with_rag(
    question: str,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    vector_store: VectorStore | None = None,
    anthropic_model: str = "claude-opus-4-6",
    nvidia_model: str = "meta/llama-3.1-70b-instruct",
) -> RAGAnswer:
    if vector_store is None:
        vector_store = VectorStore(persist_path=STORE_PATH)
        vector_store.load()

    search_results = vector_store.search(question, k=5)

    context_parts = []
    for i, r in enumerate(search_results, 1):
        context_parts.append(f"[Source {i}] (score: {r['score']:.3f})\n{r['chunk']}")
    context = "\n\n".join(context_parts) if context_parts else "No relevant documents found."

    system_prompt = (
        "You are a valve inspection data analyst. Answer the user's question using "
        "ONLY the provided context from inspection reports. Be specific and cite "
        "source files when possible. If the context doesn't contain enough information, "
        "say so clearly."
    )
    user_prompt = (
        f"Context from inspection reports:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    anthropic_client = _create_anthropic_client()
    nvidia_client = _create_nvidia_client()

    text = None
    if anthropic_client:
        try:
            response = anthropic_client.messages.create(
                model=anthropic_model,
                max_tokens=2048,
                temperature=0.1,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = "\n".join(
                block.text for block in response.content
                if getattr(block, "type", None) == "text"
            ).strip()
        except Exception:
            pass

    if not text and nvidia_client:
        try:
            response = nvidia_client.chat.completions.create(
                model=nvidia_model,
                max_tokens=2048,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = response.choices[0].message.content
            text = text.strip() if text else None
        except Exception:
            pass

    if not text:
        text = "Could not generate an answer."

    sources = [r["metadata"] for r in search_results]
    return RAGAnswer(text=text, sources=sources)
