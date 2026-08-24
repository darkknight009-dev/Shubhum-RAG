PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS inspection_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL UNIQUE,
    source_hash TEXT NOT NULL,
    extraction_success INTEGER NOT NULL DEFAULT 1 CHECK (extraction_success IN (0, 1)),
    document_no TEXT,
    document_revision TEXT,
    protocol_no TEXT,
    protocol_revision TEXT,
    valve_serial_no TEXT,
    size_mm REAL,
    model_type TEXT,
    test_type TEXT,
    cycles_completed_in_millions REAL,
    differential_pressure_mmhg REAL,
    magnification_used TEXT,
    inspection_equipment_model TEXT,
    additional_observations_tissue TEXT,
    additional_observations_frame_suture_cloth TEXT,
    raw_json TEXT NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS defects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id INTEGER NOT NULL,
    defect_type TEXT NOT NULL,
    location_token TEXT NOT NULL,
    map_target TEXT NOT NULL CHECK (map_target IN ('inflow', 'outflow')),
    FOREIGN KEY (report_id) REFERENCES inspection_reports(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS import_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_json TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    reports_imported INTEGER NOT NULL,
    defects_imported INTEGER NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reports_serial
    ON inspection_reports(valve_serial_no);
CREATE INDEX IF NOT EXISTS idx_reports_model
    ON inspection_reports(model_type);
CREATE INDEX IF NOT EXISTS idx_reports_test
    ON inspection_reports(test_type);
CREATE INDEX IF NOT EXISTS idx_reports_source_hash
    ON inspection_reports(source_hash);
CREATE INDEX IF NOT EXISTS idx_defects_report
    ON defects(report_id);
CREATE INDEX IF NOT EXISTS idx_defects_type
    ON defects(defect_type);
CREATE INDEX IF NOT EXISTS idx_defects_location
    ON defects(location_token);
CREATE INDEX IF NOT EXISTS idx_defects_target
    ON defects(map_target);

