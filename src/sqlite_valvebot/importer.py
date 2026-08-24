from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sqlite_valvebot.config import DEFAULT_DB_PATH
from sqlite_valvebot.database import write_connection


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def load_extraction_records(json_path: str | Path) -> tuple[Path, list[dict[str, Any]]]:
    path = Path(json_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("reports"), list):
        records = payload["reports"]
    elif isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        records = [payload]
    else:
        raise ValueError("Unsupported extraction JSON shape")
    return path, records


def import_extractions(
    json_path: str | Path,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int | str]:
    source_path, records = load_extraction_records(json_path)
    defects_imported = 0

    with write_connection(db_path) as connection:
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
                raise ValueError(f"Report {index} does not contain a data object")

            data = record["data"]
            source_file = str(record.get("source_file") or f"{source_path.stem}__{index}.pdf")
            source_hash = _sha256(record)
            raw_json = _canonical_json(record)

            connection.execute(
                """
                INSERT INTO inspection_reports (
                    source_file, source_hash, extraction_success, document_no,
                    document_revision, protocol_no, protocol_revision,
                    valve_serial_no, size_mm, model_type, test_type,
                    cycles_completed_in_millions, differential_pressure_mmhg,
                    magnification_used, inspection_equipment_model,
                    additional_observations_tissue,
                    additional_observations_frame_suture_cloth, raw_json,
                    imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(source_file) DO UPDATE SET
                    source_hash = excluded.source_hash,
                    extraction_success = excluded.extraction_success,
                    document_no = excluded.document_no,
                    document_revision = excluded.document_revision,
                    protocol_no = excluded.protocol_no,
                    protocol_revision = excluded.protocol_revision,
                    valve_serial_no = excluded.valve_serial_no,
                    size_mm = excluded.size_mm,
                    model_type = excluded.model_type,
                    test_type = excluded.test_type,
                    cycles_completed_in_millions = excluded.cycles_completed_in_millions,
                    differential_pressure_mmhg = excluded.differential_pressure_mmhg,
                    magnification_used = excluded.magnification_used,
                    inspection_equipment_model = excluded.inspection_equipment_model,
                    additional_observations_tissue = excluded.additional_observations_tissue,
                    additional_observations_frame_suture_cloth = excluded.additional_observations_frame_suture_cloth,
                    raw_json = excluded.raw_json,
                    imported_at = CURRENT_TIMESTAMP
                """,
                (
                    source_file,
                    source_hash,
                    1 if record.get("success", True) else 0,
                    data.get("document_no"),
                    data.get("rev"),
                    data.get("protocol_no"),
                    data.get("revision"),
                    data.get("valve_serial_no"),
                    _number(data.get("size")),
                    data.get("model_type"),
                    data.get("type_of_test"),
                    _number(data.get("cycles_completed_in_millions")),
                    _number(data.get("differential_pressure_mmHg")),
                    data.get("magnification_used"),
                    data.get("model"),
                    data.get("additional_observations_tissue"),
                    data.get("additional_observations_frame_suture_cloth"),
                    raw_json,
                ),
            )
            report_id = connection.execute(
                "SELECT id FROM inspection_reports WHERE source_file = ?",
                (source_file,),
            ).fetchone()["id"]
            connection.execute("DELETE FROM defects WHERE report_id = ?", (report_id,))

            defects = data.get("defects") or []
            for defect in defects:
                connection.execute(
                    """
                    INSERT INTO defects (report_id, defect_type, location_token, map_target)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        report_id,
                        defect.get("type"),
                        defect.get("location_token"),
                        defect.get("map_target"),
                    ),
                )
                defects_imported += 1

        connection.execute(
            """
            INSERT INTO import_runs (
                source_json, source_hash, reports_imported, defects_imported
            ) VALUES (?, ?, ?, ?)
            """,
            (str(source_path), _sha256(records), len(records), defects_imported),
        )

    return {
        "database": str(Path(db_path).expanduser().resolve()),
        "reports_imported": len(records),
        "defects_imported": defects_imported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Import extraction JSON into SQLite")
    parser.add_argument("json_file", type=Path)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    result = import_extractions(args.json_file, db_path=args.database)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

