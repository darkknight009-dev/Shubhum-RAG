from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from sqlite_valvebot.config import DEFAULT_DB_PATH


SCHEMA_PATH = Path(__file__).with_name("schema.sql")
MAX_QUERY_ROWS = 200
QUERY_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    return path


@contextmanager
def write_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = initialize_database(db_path)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


@contextmanager
def readonly_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        yield connection
    finally:
        connection.close()


def print_sql_query(sql: str, parameters: Sequence[Any]) -> None:
    print("\n[SQLite] Executing query:", flush=True)
    print(sql, flush=True)
    print(
        f"[SQLite] Parameters: {json.dumps(list(parameters), ensure_ascii=False)}",
        flush=True,
    )


def execute_readonly_query(
    sql: str,
    parameters: Sequence[Any] = (),
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    max_rows: int = MAX_QUERY_ROWS,
) -> QueryResult:
    print_sql_query(sql, parameters)
    deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS

    with readonly_connection(db_path) as connection:
        connection.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0,
            1000,
        )
        cursor = connection.execute(sql, tuple(parameters))
        columns = [item[0] for item in cursor.description or []]
        fetched = cursor.fetchmany(max_rows + 1)
        connection.set_progress_handler(None, 0)

    truncated = len(fetched) > max_rows
    rows = [dict(row) for row in fetched[:max_rows]]
    return QueryResult(columns=columns, rows=rows, truncated=truncated)


def database_counts(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    report_result = execute_readonly_query(
        "SELECT COUNT(*) AS count FROM inspection_reports",
        db_path=db_path,
    )
    defect_result = execute_readonly_query(
        "SELECT COUNT(*) AS count FROM defects",
        db_path=db_path,
    )
    return {
        "reports": int(report_result.rows[0]["count"]),
        "defects": int(defect_result.rows[0]["count"]),
    }

