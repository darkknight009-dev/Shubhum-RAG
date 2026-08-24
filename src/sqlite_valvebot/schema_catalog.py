from __future__ import annotations

from pathlib import Path

from sqlite_valvebot.config import DEFAULT_DB_PATH
from sqlite_valvebot.database import readonly_connection


TABLE_DESCRIPTIONS = {
    "inspection_reports": "One row per artificial heart valve inspection report.",
    "defects": "One row per defect mark. Join defects.report_id to inspection_reports.id.",
}

COLUMN_DESCRIPTIONS = {
    "inspection_reports.valve_serial_no": "Valve serial number.",
    "inspection_reports.source_file": "Original report PDF filename; cite this in answers.",
    "inspection_reports.model_type": "Checked valve model type.",
    "inspection_reports.inspection_equipment_model": "Inspection equipment model from the form.",
    "inspection_reports.test_type": "Checked inspection test type.",
    "inspection_reports.cycles_completed_in_millions": "Cycles completed, expressed in millions.",
    "defects.defect_type": "Normalized defect such as abrasion, peeling, or wrinkles.",
    "defects.location_token": "Valve-map position such as L1, C1, or C1L1.",
    "defects.map_target": "inflow or outflow. Treat inward as inflow and outward as outflow.",
}

ALLOWED_TABLES = frozenset(TABLE_DESCRIPTIONS)


def build_schema_catalog(db_path: str | Path = DEFAULT_DB_PATH) -> str:
    lines: list[str] = []
    with readonly_connection(db_path) as connection:
        for table in sorted(ALLOWED_TABLES):
            lines.append(f"TABLE {table}: {TABLE_DESCRIPTIONS[table]}")
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            for column in columns:
                key = f"{table}.{column['name']}"
                description = COLUMN_DESCRIPTIONS.get(key, "")
                nullable = "NOT NULL" if column["notnull"] else "NULLABLE"
                lines.append(
                    f"  - {column['name']} {column['type']} {nullable}. {description}".rstrip()
                )
            lines.append("")
    return "\n".join(lines).strip()

