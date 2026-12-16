from datetime import date, datetime, time, timedelta

from learning_agent.memory.event_builder import EventBuilder
from learning_agent.schemas import EventType

from .conftest import make_evidence, seed_windows


def _state(ts: datetime, state: str, start: datetime | None = None) -> dict:
    start = start or (ts - timedelta(minutes=1))
    return {
        "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
        "learning_state": state,
        "confidence": 0.8,
        "window_start": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "window_end": ts.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def test_dao_roundtrip(dao, config):
    evidence = make_evidence()
    dao.insert_evidence(evidence)

    rows = dao.fetch_evidence("student_test")
    assert len(rows) == 1
    assert rows[0]["presence_ratio"] == evidence.presence_ratio

    domain = dao.evidence_to_domain(rows[0])
    assert domain.eye_closed_ratio == evidence.eye_closed_ratio
    assert domain.top1_expression == evidence.top1_expression


def test_latest_evidence_returns_newest(dao):
    seed_windows(dao, count=2, hour=9)
    latest = dao.latest_evidence("student_test")
    assert latest["window_start"].startswith(str(date.today()))


def test_student_states_roundtrip(dao):
    from learning_agent.schemas import (
        ExpressionState,
        LearningState,
        StudentStateRecord,
    )

    record = StudentStateRecord(
        student_id="student_test",
        timestamp=datetime.combine(date.today(), time(10, 0)),
        learning_state=LearningState.FATIGUED,
        confidence=0.8,
        expression_state=ExpressionState.NEUTRAL_NEGATIVE,
        expression_confidence=0.6,
        evidence=["闭眼比例升高"],
        evidence_refs=["visual.eye_closed_ratio"],
        suggestion="休息一下",
        window_start=datetime.combine(date.today(), time(9, 59)),
        window_end=datetime.combine(date.today(), time(10, 0)),
    )
    dao.insert_student_state(record)

    rows = dao.fetch_student_states("student_test")
    assert len(rows) == 1
    assert rows[0]["learning_state"] == "fatigued"
    assert rows[0]["evidence"] == ["闭眼比例升高"]

    latest = dao.latest_student_state("student_test")
    assert latest["suggestion"] == "休息一下"


def test_daily_summary_upsert(dao):
    from learning_agent.schemas import DailySummaryRecord

    record = DailySummaryRecord(
        student_id="student_test",
        report_date=date.today(),
        stats={"effective_study_minutes": 100},
        report_md="# 日报 v1",
    )
    dao.upsert_daily_summary(record)
    dao.upsert_daily_summary(
        DailySummaryRecord(
            student_id="student_test",
            report_date=date.today(),
            stats={"effective_study_minutes": 120},
            report_md="# 日报 v2",
        )
    )
    saved = dao.get_daily_summary("student_test", date.today())
    assert saved["report_md"] == "# 日报 v2"
    assert saved["stats"]["effective_study_minutes"] == 120


def test_event_builder_creates_fatigue_event(dao):
    day_start = datetime.combine(date.today(), time(15, 0))
    seed_windows(dao, count=3, hour=15, eye_closed=0.45, head_down=0.6, study_minutes=95)

    states = [
        _state(day_start + timedelta(minutes=i), "fatigued")
        for i in range(1, 4)
    ]
    windows = dao.fetch_evidence("student_test")
    events = EventBuilder(min_duration_minutes=1.0).build("student_test", states, windows)

    assert len(events) == 1
    event = events[0]
    assert event.event_type is EventType.FATIGUE
    assert "疲劳" in event.summary
    assert event.evidence_snapshot["avg_eye_closed_ratio"] >= 0.4
    assert event.window_ids


def test_event_builder_skips_short_runs(dao):
    states = [
        {"timestamp": "2026-01-01T10:00:00", "learning_state": "fatigued"},
        {"timestamp": "2026-01-01T10:01:00", "learning_state": "fatigued"},
    ]
    events = EventBuilder(min_duration_minutes=5.0).build("student_test", states, [])
    assert events == []


def test_event_builder_ignores_normal(dao):
    states = [
        {"timestamp": "2026-01-01T10:00:00", "learning_state": "normal"},
        {"timestamp": "2026-01-01T10:30:00", "learning_state": "normal"},
    ]
    assert EventBuilder().build("student_test", states, []) == []