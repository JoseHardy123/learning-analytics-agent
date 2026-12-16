"""Multi-student isolation: every layer must filter by ``student_id``."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, time, timedelta

from learning_agent.api.live import LiveAnalysisStore
from learning_agent.graph.build import LearningAgent
from learning_agent.memory.embedding import HashEmbedding
from learning_agent.memory.vector_store import SemanticMemory
from learning_agent.schemas import EventType, StateEvent

from .conftest import ScriptedLLM, make_evidence, seed_windows


def test_database_isolates_students(config, dao):
    start = datetime.combine(date.today(), time(9, 0))
    dao.insert_evidence(make_evidence(student_id="student_a", start=start))
    dao.insert_evidence(make_evidence(student_id="student_b", start=start))

    assert [row["student_id"] for row in dao.fetch_evidence("student_a")] == ["student_a"]
    assert [row["student_id"] for row in dao.fetch_evidence("student_b")] == ["student_b"]
    assert dao.latest_evidence("student_a")["student_id"] == "student_a"


def test_semantic_memory_filters_by_student(tmp_path):
    memory = SemanticMemory(
        tmp_path / "chroma", collection="isolation_test", embedder=HashEmbedding()
    )
    start = datetime(2026, 12, 15, 15, 20)
    for student, summary in (
        ("student_a", "连续学习后出现疲劳，闭眼比例升高，伴随持续低头"),
        ("student_b", "连续学习后出现疲劳，闭眼比例升高，伴随持续低头"),
    ):
        memory.add_event(
            StateEvent(
                event_id=f"EVT_{student}",
                student_id=student,
                event_type=EventType.FATIGUE,
                start_time=start,
                end_time=start + timedelta(minutes=30),
                duration_minutes=30,
                summary=summary,
            )
        )

    hits = memory.query("疲劳 闭眼 低头", "student_a", top_k=5, threshold=0.0)
    assert hits
    assert all(hit["metadata"]["student_id"] == "student_a" for hit in hits)


def test_ask_scopes_tools_to_given_student(config, dao):
    seed_windows(dao, count=2, student_id="student_b")
    router = json.dumps(
        {
            "task_type": "open_question",
            "need_visual": True,
            "need_statistics": True,
            "need_history": True,
            "need_similar_events": False,
            "time_range": "today",
            "reason": "test",
        },
        ensure_ascii=False,
    )
    agent = LearningAgent(
        config, llm=ScriptedLLM([router, "已分析。"]), dao=dao, enable_semantic=False
    )

    agent.ask("我今天学了多久？", student_id="student_b")

    with sqlite3.connect(dao.db_path) as conn:
        row = conn.execute("select student_id from agent_run order by id desc limit 1").fetchone()
    assert row[0] == "student_b"


def test_live_analysis_store_filters_student():
    store = LiveAnalysisStore(maxlen=5)
    store.add({"student_id": "student_a", "window": "10:00", "status": "passed"})
    store.add({"student_id": "student_b", "window": "10:05", "status": "passed"})

    assert [item["window"] for item in store.recent(student_id="student_a")] == ["10:00"]
    assert len(store.recent()) == 2