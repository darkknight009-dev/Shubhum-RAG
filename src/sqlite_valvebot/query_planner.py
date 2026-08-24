from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import anthropic
from openai import OpenAI

from sqlite_valvebot.query_guard import validate_readonly_sql


DEFAULT_MODEL = "claude-opus-4-6"
NVIDIA_MODEL = "meta/llama-3.1-70b-instruct"
XKIRO_MODEL = "qwen/qwen3.8-max"
XKIRO_BASE_URL = "https://api.xkiro.com/v1"


@dataclass(frozen=True)
class QueryPlan:
    sql: str
    parameters: list[Any]


QUERY_TOOL = {
    "name": "run_readonly_sql",
    "description": "Create one safe read-only SQLite query for the user's question.",
    "input_schema": {
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": "One SELECT or WITH SELECT statement using ? placeholders for values.",
            },
            "parameters": {
                "type": "array",
                "description": "Values for the SQL ? placeholders in order.",
                "items": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "number"},
                        {"type": "boolean"},
                        {"type": "null"},
                    ]
                },
            },
        },
        "required": ["sql", "parameters"],
        "additionalProperties": False,
    },
}

OPENAI_TOOL = {
    "type": "function",
    "function": {
        "name": "run_readonly_sql",
        "description": "Create one safe read-only SQLite query for the user's question.",
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "One SELECT or WITH SELECT statement using ? placeholders for values.",
                },
                "parameters": {
                    "type": "array",
                    "description": "Values for the SQL ? placeholders in order.",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "number"},
                            {"type": "boolean"},
                            {"type": "null"},
                        ]
                    },
                },
            },
            "required": ["sql", "parameters"],
            "additionalProperties": False,
        },
    },
}


SYSTEM_PROMPT = (
    "Translate valve inspection questions into SQLite. Use only the supplied "
    "schema. Return one SELECT query through the tool. Use ? parameters for "
    "all user-provided values. Never use mutation, PRAGMA, or schema-changing SQL. "
    "Use defects.report_id = inspection_reports.id for report/defect joins."
)


def _plan_with_anthropic(
    client: anthropic.Anthropic,
    model: str,
    schema_catalog: str,
    history: list[dict[str, str]] | None,
    question: str,
) -> QueryPlan:
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        temperature=0.1,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Database schema:\n{schema_catalog}\n\n"
                    f"Recent conversation:\n{history or []}\n\n"
                    f"Question:\n{question}"
                ),
            }
        ],
        tools=[QUERY_TOOL],
        tool_choice={"type": "tool", "name": "run_readonly_sql"},
    )
    tool_input = next(
        block.input
        for block in response.content
        if block.type == "tool_use" and block.name == "run_readonly_sql"
    )
    sql = str(tool_input["sql"])
    parameters = list(tool_input.get("parameters", []))
    return QueryPlan(
        sql=validate_readonly_sql(sql, parameters),
        parameters=parameters,
    )


def _plan_with_openai(
    client: OpenAI,
    model: str,
    schema_catalog: str,
    history: list[dict[str, str]] | None,
    question: str,
) -> QueryPlan:
    response = client.chat.completions.create(
        model=model,
        max_tokens=1024,
        temperature=0.1,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Database schema:\n{schema_catalog}\n\n"
                    f"Recent conversation:\n{history or []}\n\n"
                    f"Question:\n{question}"
                ),
            },
        ],
        tools=[OPENAI_TOOL],
        tool_choice={"type": "function", "function": {"name": "run_readonly_sql"}},
        timeout=30.0,
    )
    tool_call = response.choices[0].message.tool_calls[0]
    tool_input = json.loads(tool_call.function.arguments)
    sql = str(tool_input["sql"])
    parameters = list(tool_input.get("parameters", []))
    return QueryPlan(
        sql=validate_readonly_sql(sql, parameters),
        parameters=parameters,
    )


def plan_query(
    question: str,
    schema_catalog: str,
    history: list[dict[str, str]] | None = None,
    *,
    client: anthropic.Anthropic | OpenAI | None = None,
    model: str = DEFAULT_MODEL,
) -> QueryPlan:
    if client is None:
        # Priority: xkiro > anthropic > nvidia
        xkiro_key = os.getenv("XKIRO_API_KEY")
        if xkiro_key:
            client = OpenAI(api_key=xkiro_key, base_url=XKIRO_BASE_URL, timeout=30.0)
            model = XKIRO_MODEL
        else:
            anthropic_key = os.getenv("ANTHROPIC_API_KEY")
            if anthropic_key:
                client = anthropic.Anthropic(api_key=anthropic_key)
            else:
                nvidia_key = os.getenv("NVIDIA_API_KEY")
                if nvidia_key:
                    client = OpenAI(api_key=nvidia_key, base_url="https://integrate.api.nvidia.com/v1", timeout=30.0)
                    model = NVIDIA_MODEL
                else:
                    raise RuntimeError("No API keys configured")

    if isinstance(client, anthropic.Anthropic):
        return _plan_with_anthropic(client, model, schema_catalog, history, question)
    else:
        return _plan_with_openai(client, model, schema_catalog, history, question)
