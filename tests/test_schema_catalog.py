import json
from pathlib import Path

from sqlite_valvebot.importer import import_extractions
from sqlite_valvebot.schema_catalog import build_schema_catalog


def test_catalog_explains_tables_and_business_synonyms(tmp_path: Path) -> None:
    source = tmp_path / "empty.json"
    source.write_text(json.dumps({"reports": []}))
    database = tmp_path / "catalog.db"
    import_extractions(source, db_path=database)

    catalog = build_schema_catalog(database)

    assert "TABLE inspection_reports" in catalog
    assert "TABLE defects" in catalog
    assert "defects.report_id" in catalog
    assert "inward as inflow" in catalog

