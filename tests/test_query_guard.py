import pytest

from sqlite_valvebot.query_guard import UnsafeQueryError, validate_readonly_sql


def test_allows_parameterized_select_and_cte() -> None:
    assert validate_readonly_sql(
        "SELECT * FROM defects WHERE defect_type = ?",
        ["peeling"],
    ).startswith("SELECT")
    assert validate_readonly_sql(
        "WITH selected AS (SELECT * FROM defects) SELECT * FROM selected",
        [],
    ).startswith("WITH")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM defects",
        "DROP TABLE defects",
        "PRAGMA table_info(defects)",
        "SELECT * FROM defects; SELECT * FROM inspection_reports",
        "SELECT * FROM sqlite_master",
    ],
)
def test_blocks_unsafe_sql(sql: str) -> None:
    with pytest.raises(UnsafeQueryError):
        validate_readonly_sql(sql, [])


def test_rejects_parameter_count_mismatch() -> None:
    with pytest.raises(UnsafeQueryError, match="placeholder"):
        validate_readonly_sql(
            "SELECT * FROM inspection_reports WHERE valve_serial_no = ?",
            [],
        )

