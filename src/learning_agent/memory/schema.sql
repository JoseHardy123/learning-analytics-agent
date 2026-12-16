-- Schema for the structured ("source of truth") memory.
-- ChromaDB only ever stores summaries + ids; full metrics live here.

CREATE TABLE IF NOT EXISTS visual_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    window_seconds REAL NOT NULL,
    frames_total INTEGER NOT NULL DEFAULT 0,
    frames_with_face INTEGER NOT NULL DEFAULT 0,
    expression_frames INTEGER NOT NULL DEFAULT 0,
    presence_ratio REAL NOT NULL DEFAULT 0,
    face_valid_ratio REAL NOT NULL DEFAULT 0,
    avg_face_confidence REAL NOT NULL DEFAULT 0,
    expression_distribution TEXT NOT NULL DEFAULT '{}',
    top1_expression TEXT NOT NULL DEFAULT 'neutral',
    top1_expression_confidence REAL NOT NULL DEFAULT 0,
    avg_head_pitch REAL NOT NULL DEFAULT 0,
    avg_head_yaw REAL NOT NULL DEFAULT 0,
    avg_head_roll REAL NOT NULL DEFAULT 0,
    head_down_ratio REAL NOT NULL DEFAULT 0,
    head_away_ratio REAL NOT NULL DEFAULT 0,
    eye_closed_ratio REAL NOT NULL DEFAULT 0,
    long_eye_closure_count INTEGER NOT NULL DEFAULT 0,
    avg_eye_closure_duration REAL NOT NULL DEFAULT 0,
    continuous_study_minutes REAL NOT NULL DEFAULT 0,
    continuous_absence_minutes REAL NOT NULL DEFAULT 0,
    identity_confidence REAL,
    quality TEXT NOT NULL DEFAULT 'low',
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_visual_window
    ON visual_evidence (student_id, window_start, window_end);
CREATE INDEX IF NOT EXISTS idx_visual_student_time
    ON visual_evidence (student_id, window_start);

CREATE TABLE IF NOT EXISTS student_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    learning_state TEXT NOT NULL,
    confidence REAL NOT NULL,
    expression_state TEXT NOT NULL,
    expression_confidence REAL NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    evidence_refs TEXT NOT NULL DEFAULT '[]',
    suggestion TEXT NOT NULL DEFAULT '',
    trigger_type TEXT NOT NULL DEFAULT 'periodic',
    model_name TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT 'v1',
    window_start TEXT,
    window_end TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_state_student_time
    ON student_state (student_id, timestamp);

CREATE TABLE IF NOT EXISTS state_event (
    event_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    duration_minutes REAL NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    evidence_snapshot TEXT NOT NULL DEFAULT '{}',
    window_ids TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_event_student_time
    ON state_event (student_id, start_time);
CREATE INDEX IF NOT EXISTS idx_event_type
    ON state_event (student_id, event_type, start_time);

CREATE TABLE IF NOT EXISTS daily_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    report_date TEXT NOT NULL,
    stats TEXT NOT NULL DEFAULT '{}',
    report_md TEXT NOT NULL DEFAULT '',
    report_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (student_id, report_date)
);

CREATE TABLE IF NOT EXISTS agent_run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type TEXT NOT NULL,
    trigger_type TEXT NOT NULL DEFAULT 'manual',
    student_id TEXT NOT NULL DEFAULT '',
    input TEXT NOT NULL DEFAULT '{}',
    tool_calls TEXT NOT NULL DEFAULT '[]',
    output TEXT NOT NULL DEFAULT '{}',
    validation_status TEXT NOT NULL DEFAULT 'pending',
    retry_count INTEGER NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_run_time ON agent_run (created_at);