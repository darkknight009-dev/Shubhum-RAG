import json
from pathlib import Path

from sqlite_valvebot.database import database_counts, execute_readonly_query
from sqlite_valvebot.importer import import_extractions


def _payload() -> dict:
    return {
        "total_files": 1,
        "reports": [
            {
                "source_file": "report__1.pdf",
                "success": True,
                "data": {
                    "document_no": "35163",
                    "rev": "M",
                    "protocol_no": "DOC-001",
                    "revision": "B",
                    "valve_serial_no": "12345",
                    "size": 29,
                    "model_type": "SAPIEN X4S Model 14500RSL",
                    "type_of_test": "accelerated wear test",
                    "cycles_completed_in_millions": "2000",
                    "differential_pressure_mmHg": "",
                    "magnification_used": "8x",
                    "model": "SME 645",
                    "additional_observations_tissue": "",
                    "additional_observations_frame_suture_cloth": "",
                    "defects": [
                        {
                            "type": "peeling",
                            "location_token": "C1L1",
                            "map_target": "outflow",
                        }
                    ],
                },
            }
        ],
    }


def test_import_and_reimport_are_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "reports.json"
    source.write_text(json.dumps(_payload()))
    database = tmp_path / "reports.db"

    import_extractions(source, db_path=database)
    import_extractions(source, db_path=database)

    assert database_counts(database) == {"reports": 1, "defects": 1}
    result = execute_readonly_query(
        """
        SELECT r.valve_serial_no, d.defect_type, d.location_token, d.map_target
        FROM inspection_reports AS r
        JOIN defects AS d ON d.report_id = r.id
        WHERE d.defect_type = ?
        """,
        ["peeling"],
        db_path=database,
    )
    assert result.rows == [
        {
            "valve_serial_no": "12345",
            "defect_type": "peeling",
            "location_token": "C1L1",
            "map_target": "outflow",
        }
    ]


def test_query_is_printed_before_execution(tmp_path: Path, capsys) -> None:
    source = tmp_path / "reports.json"
    source.write_text(json.dumps(_payload()))
    database = tmp_path / "reports.db"
    import_extractions(source, db_path=database)

    execute_readonly_query(
        "SELECT valve_serial_no FROM inspection_reports WHERE size_mm = ?",
        [29],
        db_path=database,
    )

    output = capsys.readouterr().out
    assert "[SQLite] Executing query:" in output
    assert "SELECT valve_serial_no" in output
    assert "[SQLite] Parameters: [29]" in output

