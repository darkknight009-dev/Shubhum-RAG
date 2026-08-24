from __future__ import annotations

import re
from typing import Any, Sequence

from sqlglot import exp, parse
from sqlglot.errors import ParseError

from sqlite_valvebot.schema_catalog import ALLOWED_TABLES
from sqlite_valvebot.database import readonly_connection
from sqlite_valvebot.config import DEFAULT_DB_PATH


class UnsafeQueryError(ValueError):
    """Raised when generated SQL is not a safe read-only query."""


FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE)\b",
    re.IGNORECASE,
)


_COLUMN_CACHE: dict[str, set[str]] = {}


def _get_allowed_columns(table: str) -> set[str]:
    if table not in _COLUMN_CACHE:
        with readonly_connection(DEFAULT_DB_PATH) as connection:
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            _COLUMN_CACHE[table] = {col["name"] for col in columns}
    return _COLUMN_CACHE[table]


def validate_readonly_sql(sql: str, parameters: Sequence[Any]) -> str:
    cleaned = sql.strip()
    if not cleaned:
        raise UnsafeQueryError("SQL query is empty")
    without_trailing_semicolon = cleaned[:-1].rstrip() if cleaned.endswith(";") else cleaned
    if ";" in without_trailing_semicolon:
        raise UnsafeQueryError("Multiple SQL statements are not allowed")
    if FORBIDDEN_KEYWORDS.search(without_trailing_semicolon):
        raise UnsafeQueryError("Only read-only SELECT queries are allowed")
    if not re.match(r"^(SELECT|WITH)\b", without_trailing_semicolon, re.IGNORECASE):
        raise UnsafeQueryError("Query must start with SELECT or WITH")
    if without_trailing_semicolon.count("?") != len(parameters):
        raise UnsafeQueryError("SQL placeholder count does not match parameters")

    try:
        expressions = parse(without_trailing_semicolon, read="sqlite")
    except ParseError as exc:
        raise UnsafeQueryError(f"Generated SQL is invalid: {exc}") from exc
    if len(expressions) != 1 or expressions[0].find(exp.Select) is None:
        raise UnsafeQueryError("Exactly one SELECT query is required")

    tables = {table.name for table in expressions[0].find_all(exp.Table)}
    cte_names = {cte.alias_or_name for cte in expressions[0].find_all(exp.CTE)}
    unknown_tables = tables - ALLOWED_TABLES - cte_names
    if unknown_tables:
        raise UnsafeQueryError(
            f"Query references unapproved tables: {', '.join(sorted(unknown_tables))}"
        )
    if not (tables & ALLOWED_TABLES):
        raise UnsafeQueryError("Query must reference an approved table")

    # Build alias -> table mapping
    alias_to_table: dict[str, str] = {}
    for table in expressions[0].find_all(exp.Table):
        if table.alias:
            alias_to_table[table.alias] = table.name
        alias_to_table[table.name] = table.name

    # Validate column references exist in their tables
    select = expressions[0].find(exp.Select)
    for column in select.find_all(exp.Column):
        if column.table:
            table_ref = column.table
            col_name = column.name
            # Resolve alias to actual table name
            actual_table = alias_to_table.get(table_ref, table_ref)
            if actual_table in ALLOWED_TABLES:
                allowed_cols = _get_allowed_columns(actual_table)
                if col_name not in allowed_cols:
                    raise UnsafeQueryError(
                        f"Column '{table_ref}.{col_name}' does not exist on table '{actual_table}'. "
                        f"Valid columns: {', '.join(sorted(allowed_cols))}"
                    )

    return without_trailing_semicolon
