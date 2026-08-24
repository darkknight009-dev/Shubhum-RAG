from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
from openai import OpenAI

from sqlite_valvebot.config import DEFAULT_DB_PATH
from sqlite_valvebot.database import QueryResult, execute_readonly_query
from sqlite_valvebot.query_planner import DEFAULT_MODEL, QueryPlan, plan_query
from sqlite_valvebot.schema_catalog import build_schema_catalog
from sqlite_valvebot.vector_store import VectorStore, STORE_PATH


@dataclass(frozen=True)
class ChatAnswer:
    text: str
    plan: QueryPlan | None = None
    result: QueryResult | None = None
    rag_sources: list[dict[str, Any]] | None = None


NVIDIA_MODEL = "meta/llama-3.1-70b-instruct"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
XKIRO_MODEL = "qwen/qwen3.8-max"
XKIRO_BASE_URL = "https://api.xkiro.com/v1"


def _create_xkiro_client() -> OpenAI | None:
    api_key = os.getenv("XKIRO_API_KEY")
    if api_key:
        return OpenAI(api_key=api_key, base_url=XKIRO_BASE_URL, timeout=30.0)
    return None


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


def _try_openai(
    client: OpenAI,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
) -> str | None:
    try:
        response = client.chat.completions.create(
            model=model,
            max_tokens=1024,
            temperature=0.1,
            messages=[{"role": "system", "content": system}, *messages],
            timeout=30.0,
        )
        text = response.choices[0].message.content
        return text.strip() if text else None
    except Exception as e:
        print(f"OpenAI API error: {e}")
        return None


def _try_anthropic(
    client: anthropic.Anthropic,
    model: str,
    system: str,
    messages: list[dict[str, Any]],
) -> str | None:
    try:
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            temperature=0.1,
            system=system,
            messages=messages,
        )
        text = "\n".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ).strip()
        return text if text else None
    except Exception:
        return None


ANSWER_SYSTEM = (
    "You are a data analyst. Answer the user question using ONLY the provided data. "
    "Do not write SQL. Do not invent data. If no rows match, say so clearly. "
    "Include valve serial numbers and source_file when present in the data."
)


def _plan_with_fallback(
    question: str,
    catalog: str,
    history: list[dict[str, str]] | None,
    xkiro_client: OpenAI | None,
    anthropic_client: anthropic.Anthropic | None,
    nvidia_client: OpenAI | None,
) -> QueryPlan:
    if xkiro_client:
        try:
            return plan_query(question, catalog, history, client=xkiro_client, model=XKIRO_MODEL)
        except Exception:
            pass
    if anthropic_client:
        try:
            return plan_query(question, catalog, history, client=anthropic_client, model=DEFAULT_MODEL)
        except Exception:
            pass
    if nvidia_client:
        return plan_query(question, catalog, history, client=nvidia_client, model=NVIDIA_MODEL)
    raise RuntimeError("No working API client available")


def _answer_with_rag(
    question: str,
    xkiro_client: OpenAI | None,
    anthropic_client: anthropic.Anthropic | None,
    nvidia_client: OpenAI | None,
) -> ChatAnswer:
    from sqlite_valvebot.vector_store import STORE_PATH as _STORE_PATH

    vector_store = VectorStore(persist_path=_STORE_PATH)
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

    text = None
    if xkiro_client:
        text = _try_openai(xkiro_client, XKIRO_MODEL, system_prompt, [{"role": "user", "content": user_prompt}])
    if not text and anthropic_client:
        text = _try_anthropic(anthropic_client, DEFAULT_MODEL, system_prompt, [{"role": "user", "content": user_prompt}])
    if not text and nvidia_client:
        text = _try_openai(nvidia_client, NVIDIA_MODEL, system_prompt, [{"role": "user", "content": user_prompt}])

    if not text:
        text = "Could not generate an answer from documents."

    sources = [r["metadata"] for r in search_results]
    return ChatAnswer(text=text, rag_sources=sources)


def answer_database_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> ChatAnswer:
    xkiro_client = _create_xkiro_client()
    anthropic_client = _create_anthropic_client()
    nvidia_client = _create_nvidia_client()

    if not xkiro_client and not anthropic_client and not nvidia_client:
        raise RuntimeError("No API keys configured")

    vector_store = VectorStore(persist_path=STORE_PATH)
    has_docs = vector_store.load() and len(vector_store.chunks) > 0

    if has_docs:
        try:
            return _answer_with_rag(question, xkiro_client, anthropic_client, nvidia_client)
        except Exception as e:
            print(f"RAG failed, falling back to SQL: {e}")

    catalog = build_schema_catalog(db_path)

    plan = _plan_with_fallback(
        question, catalog, history, xkiro_client, anthropic_client, nvidia_client
    )
    result = execute_readonly_query(
        plan.sql,
        plan.parameters,
        db_path=db_path,
    )

    system_prompt = (
        "You are a data analyst. A SQL query was executed to answer the user's question. "
        "The returned data IS the answer (already filtered). Present the data clearly. "
        "Do not write SQL. Do not say 'no information' if rows exist. "
        "Include valve serial numbers and source_file when present. "
        "State clearly only when zero rows are returned."
    )
    messages = [
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Executed SQL: {plan.sql}\n"
                f"Parameters: {json.dumps(plan.parameters)}\n"
                f"Result columns: {json.dumps(result.columns)}\n"
                f"Result rows: {json.dumps(result.rows, ensure_ascii=False)}\n"
                f"Truncated: {result.truncated}\n\n"
                f"Answer based only on this data:"
            ),
        }
    ]

    text = None
    if xkiro_client:
        text = _try_openai(xkiro_client, XKIRO_MODEL, system_prompt, messages)
    if not text and anthropic_client:
        text = _try_anthropic(anthropic_client, DEFAULT_MODEL, system_prompt, messages)
    if not text and nvidia_client:
        text = _try_openai(nvidia_client, NVIDIA_MODEL, system_prompt, messages)

    if not text:
        text = "No answer was returned for the query result."
    return ChatAnswer(text=text, plan=plan, result=result)
