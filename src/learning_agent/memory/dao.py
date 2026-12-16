"""Data-access layer over SQLite (structured memory)."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from ..schemas import (
    DailySummaryRecord,
    ExpressionDistribution,
    StateEvent,
    StudentStateRecord,
    VisualEvidence,
)
from .db import transaction, init_db

ISO = "%Y-%m-%dT%H:%M:%S"


def _iso(value: datetime | date | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return value.isoformat()


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, ISO)
    except ValueError:
        return datetime.fromisoformat(value)


def _row_to_evidence(row: Any) -> dict[str, Any]:
    data = dict(row)
    data["expression_distribution"] = json.loads(
        data.get("expression_distribution") or "{}"
    )
    return data


class LearningDAO:
    """Single writer/reader façade; every method opens a short-lived connection."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser()
        self._local = threading.local()
        init_db(self.db_path)

    @contextmanager
    def atomic(self):
        current = getattr(self._local, "connection", None)
        if current is not None:
            yield current
            return
        with transaction(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._local.connection = conn
            try:
                yield conn
            finally:
                self._local.connection = None

    @contextmanager
    def _connection(self):
        current = getattr(self._local, "connection", None)
        if current is not None:
            yield current
        else:
            with transaction(self.db_path) as conn:
                yield conn

    def count_evidence(self, student_id: str) -> int:
        with self._connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM visual_evidence WHERE student_id=?",
                                    (student_id,)).fetchone()[0])

    def window_revision(self, student_id, lo, hi):
        with self._connection() as conn:
            return tuple(conn.execute(
                f"SELECT COALESCE(MAX(id), 0) FROM {table} WHERE student_id=? AND window_end>? AND window_start<?",
                (student_id, _iso(lo), _iso(hi)),
            ).fetchone()[0] for table in ("visual_evidence", "student_state"))

    def invalidate_reports(self, student_id, start, end):
        with self._connection() as conn:
            conn.execute("DELETE FROM daily_summary WHERE student_id=? AND report_date BETWEEN ? AND ?",
                         (student_id, start.date().isoformat(), (end - timedelta(microseconds=1)).date().isoformat()))


    # ------------------------------------------------------------------ visual
    def insert_evidence(self, ev: VisualEvidence) -> int:
        payload = (
            ev.student_id,
            _iso(ev.window_start),
            _iso(ev.window_end),
            ev.window_seconds,
            ev.frames_total,
            ev.frames_with_face,
            ev.expression_frames,
            ev.presence_ratio,
            ev.face_valid_ratio,
            ev.avg_face_confidence,
            json.dumps(ev.expression_distribution.model_dump(), ensure_ascii=False),
            ev.top1_expression,
            ev.top1_expression_confidence,
            ev.avg_head_pitch,
            ev.avg_head_yaw,
            ev.avg_head_roll,
            ev.head_down_ratio,
            ev.head_away_ratio,
            ev.eye_closed_ratio,
            ev.long_eye_closure_count,
            ev.avg_eye_closure_duration,
            ev.continuous_study_minutes,
            ev.continuous_absence_minutes,
            ev.identity_confidence,
            ev.quality.value,
            _iso(datetime.now()),
        )
        if ev.window_end <= ev.window_start:
            raise ValueError("empty evidence window")
        with self.atomic() as conn:
            existing = conn.execute(
                "SELECT * FROM visual_evidence WHERE student_id=? AND window_start=? AND window_end=?",
                (ev.student_id, _iso(ev.window_start), _iso(ev.window_end)),
            ).fetchone()
            if existing:
                # A retry must refer to the same observations, not just the same clock.
                if tuple(existing)[1:-1] != payload[:-1]:
                    raise ValueError("已有不同证据占用了该时间窗口")
                return int(existing["id"])
            if conn.execute(
                "SELECT 1 FROM visual_evidence WHERE student_id=? AND window_start < ? AND window_end > ? LIMIT 1",
                (ev.student_id, _iso(ev.window_end), _iso(ev.window_start)),
            ).fetchone():
                raise ValueError("该学生的时间段已有记录，请指定实际视频起点或使用独立学习者")
            self.invalidate_reports(ev.student_id, ev.window_start, ev.window_end)
            cur = conn.execute(
                """INSERT INTO visual_evidence (
                    student_id, window_start, window_end, window_seconds,
                    frames_total, frames_with_face, expression_frames,
                    presence_ratio, face_valid_ratio, avg_face_confidence,
                    expression_distribution, top1_expression, top1_expression_confidence,
                    avg_head_pitch, avg_head_yaw, avg_head_roll,
                    head_down_ratio, head_away_ratio,
                    eye_closed_ratio, long_eye_closure_count, avg_eye_closure_duration,
                    continuous_study_minutes, continuous_absence_minutes,
                    identity_confidence, quality, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                payload,
            )

            return int(cur.lastrowid or 0)

    def fetch_evidence(
        self,
        student_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM visual_evidence WHERE student_id = ?"
        args: list[Any] = [student_id]
        if start:
            sql += " AND window_end > ?"
            args.append(_iso(start))
        if end:
            sql += " AND window_start < ?"
            args.append(_iso(end))
        sql += " ORDER BY window_start ASC"
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        with self._connection() as conn:
            return [_row_to_evidence(r) for r in conn.execute(sql, args)]

    def latest_evidence(self, student_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM visual_evidence WHERE student_id = ? "
                "ORDER BY window_start DESC LIMIT 1",
                (student_id,),
            ).fetchone()
            return _row_to_evidence(row) if row else None

    def get_evidence_at(
        self, student_id: str, window_start: datetime
    ) -> dict[str, Any] | None:
        """Exact-window lookup (windows are the unit of analysis, not ranges)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM visual_evidence WHERE student_id = ? AND window_start = ?",
                (student_id, _iso(window_start)),
            ).fetchone()
            return _row_to_evidence(row) if row else None

    def evidence_to_domain(self, row: dict[str, Any]) -> VisualEvidence:
        return VisualEvidence(
            student_id=row["student_id"],
            window_start=_parse_dt(row["window_start"]),
            window_end=_parse_dt(row["window_end"]),
            window_seconds=row["window_seconds"],
            frames_total=row["frames_total"],
            frames_with_face=row["frames_with_face"],
            expression_frames=row["expression_frames"],
            presence_ratio=row["presence_ratio"],
            face_valid_ratio=row["face_valid_ratio"],
            avg_face_confidence=row["avg_face_confidence"],
            expression_distribution=ExpressionDistribution(
                **row["expression_distribution"]
            ),
            top1_expression=row["top1_expression"],
            top1_expression_confidence=row["top1_expression_confidence"],
            avg_head_pitch=row["avg_head_pitch"],
            avg_head_yaw=row["avg_head_yaw"],
            avg_head_roll=row["avg_head_roll"],
            head_down_ratio=row["head_down_ratio"],
            head_away_ratio=row["head_away_ratio"],
            eye_closed_ratio=row["eye_closed_ratio"],
            long_eye_closure_count=row["long_eye_closure_count"],
            avg_eye_closure_duration=row["avg_eye_closure_duration"],
            continuous_study_minutes=row["continuous_study_minutes"],
            continuous_absence_minutes=row["continuous_absence_minutes"],
            identity_confidence=row["identity_confidence"],
        )

    # ----------------------------------------------------------------- states
    def insert_student_state(self, rec: StudentStateRecord) -> int:
        with self.atomic() as conn:
            if rec.window_start and rec.window_end:
                conn.execute("DELETE FROM student_state WHERE student_id=? AND window_start=? AND window_end=?",
                             (rec.student_id, _iso(rec.window_start), _iso(rec.window_end)))
                self.invalidate_reports(rec.student_id, rec.window_start, rec.window_end)
            cur = conn.execute(
                """INSERT INTO student_state (
                    student_id, timestamp, learning_state, confidence,
                    expression_state, expression_confidence, evidence, evidence_refs,
                    suggestion, trigger_type, model_name, prompt_version,
                    window_start, window_end, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.student_id,
                    _iso(rec.timestamp),
                    rec.learning_state.value,
                    rec.confidence,
                    rec.expression_state.value,
                    rec.expression_confidence,
                    json.dumps(rec.evidence, ensure_ascii=False),
                    json.dumps(rec.evidence_refs, ensure_ascii=False),
                    rec.suggestion,
                    rec.trigger_type,
                    rec.model_name,
                    rec.prompt_version,
                    _iso(rec.window_start),
                    _iso(rec.window_end),
                    _iso(datetime.now()),
                ),
            )

            return int(cur.lastrowid or 0)

    def fetch_student_states(
        self,
        student_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM student_state WHERE student_id = ?"
        args: list[Any] = [student_id]
        if start:
            sql += " AND COALESCE(window_end,timestamp) > ?"
            args.append(_iso(start))
        if end:
            sql += " AND COALESCE(window_start,timestamp) < ?"
            args.append(_iso(end))
        sql += " ORDER BY timestamp ASC"
        with self._connection() as conn:
            rows = []
            for r in conn.execute(sql, args):
                d = dict(r)
                d["evidence"] = json.loads(d["evidence"] or "[]")
                d["evidence_refs"] = json.loads(d["evidence_refs"] or "[]")
                rows.append(d)
            return rows

    def latest_student_state(self, student_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM student_state WHERE student_id = ? "
                "ORDER BY timestamp DESC LIMIT 1",
                (student_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["evidence"] = json.loads(d["evidence"] or "[]")
            d["evidence_refs"] = json.loads(d["evidence_refs"] or "[]")
            return d

    # ----------------------------------------------------------------- events
    def insert_event(self, ev: StateEvent) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO state_event (
                    event_id, student_id, event_type, start_time, end_time,
                    duration_minutes, summary, evidence_snapshot, window_ids, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    ev.event_id,
                    ev.student_id,
                    ev.event_type.value,
                    _iso(ev.start_time),
                    _iso(ev.end_time),
                    ev.duration_minutes,
                    ev.summary,
                    json.dumps(ev.evidence_snapshot, ensure_ascii=False, default=str),
                    json.dumps(ev.window_ids),
                    _iso(datetime.now()),
                ),
            )

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM state_event WHERE event_id = ?", (event_id,)
            ).fetchone()
            return self._event_row(row) if row else None

    def list_events(
        self,
        student_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        event_type: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM state_event WHERE student_id = ?"
        args: list[Any] = [student_id]
        if start:
            sql += " AND start_time >= ?"
            args.append(_iso(start))
        if end:
            sql += " AND start_time < ?"
            args.append(_iso(end))
        if event_type:
            sql += " AND event_type = ?"
            args.append(event_type)
        sql += " ORDER BY start_time DESC"
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        with self._connection() as conn:
            return [self._event_row(r) for r in conn.execute(sql, args)]

    @staticmethod
    def _event_row(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["evidence_snapshot"] = json.loads(d["evidence_snapshot"] or "{}")
        d["window_ids"] = json.loads(d["window_ids"] or "[]")
        return d

    # ---------------------------------------------------------------- reports
    def upsert_daily_summary(self, rec: DailySummaryRecord) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO daily_summary (
                    student_id, report_date, stats, report_md, report_json, created_at
                ) VALUES (?,?,?,?,?,?)
                ON CONFLICT(student_id, report_date) DO UPDATE SET
                    stats = excluded.stats,
                    report_md = excluded.report_md,
                    report_json = excluded.report_json,
                    created_at = excluded.created_at""",
                (
                    rec.student_id,
                    rec.report_date.isoformat(),
                    json.dumps(rec.stats, ensure_ascii=False, default=str),
                    rec.report_md,
                    json.dumps(rec.report_json, ensure_ascii=False, default=str),
                    _iso(rec.created_at),
                ),
            )

    def get_daily_summary(
        self, student_id: str, report_date: date | str
    ) -> dict[str, Any] | None:
        ds = report_date if isinstance(report_date, str) else report_date.isoformat()
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM daily_summary WHERE student_id = ? AND report_date = ?",
                (student_id, ds),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["stats"] = json.loads(d["stats"] or "{}")
            d["report_json"] = json.loads(d["report_json"] or "{}")
            return d

    def list_daily_summaries(self, student_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_summary WHERE student_id = ? "
                "ORDER BY report_date DESC LIMIT ?",
                (student_id, limit),
            )
            out = []
            for r in rows:
                d = dict(r)
                d["stats"] = json.loads(d["stats"] or "{}")
                d["report_json"] = json.loads(d["report_json"] or "{}")
                out.append(d)
            return out

    # ------------------------------------------------------------- agent runs
    def insert_agent_run(
        self,
        task_type: str,
        trigger_type: str,
        student_id: str,
        input_payload: dict[str, Any],
        tool_calls: Iterable[dict[str, Any]],
        output: dict[str, Any],
        validation_status: str,
        retry_count: int,
        latency_ms: int,
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """INSERT INTO agent_run (
                    task_type, trigger_type, student_id, input, tool_calls, output,
                    validation_status, retry_count, latency_ms, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    task_type,
                    trigger_type,
                    student_id,
                    json.dumps(input_payload, ensure_ascii=False, default=str),
                    json.dumps(list(tool_calls), ensure_ascii=False, default=str),
                    json.dumps(output, ensure_ascii=False, default=str),
                    validation_status,
                    retry_count,
                    latency_ms,
                    _iso(datetime.now()),
                ),
            )

            return int(cur.lastrowid or 0)
