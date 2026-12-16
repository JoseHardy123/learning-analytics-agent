"""Regression coverage for time, ownership, validation and persistent memory."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest.mock import Mock, patch
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from learning_agent.api.server import create_app
from learning_agent.api.jobs import Job, JobManager
from learning_agent.graph.build import LearningAgent
from learning_agent.memory.event_builder import EventBuilder
from learning_agent.memory.embedding import HashEmbedding
from learning_agent.memory.vector_store import SemanticMemory
from learning_agent.perception.eye_state import EyeReading
from learning_agent.perception.pipeline import PerceptionPipeline
from learning_agent.perception.video_source import Frame
from learning_agent.perception.window import SessionTracker, WindowAccumulator
from learning_agent.runner import SessionRunner
from learning_agent.tools.statistics import StatisticsTool
from learning_agent.tools.memory import MemoryTool
from learning_agent.trigger.trigger_manager import TriggerManager
from learning_agent.utils import day_bounds
from learning_agent.validation.schema_validator import SchemaValidator, validate_report_payload
from .conftest import ScriptedLLM, make_evidence, valid_analysis

T = datetime(2026, 1, 2)
MIN = timedelta(minutes=1)


def state(i):
    return dict(timestamp=T + (i+1)*MIN, window_start=T + i*MIN,
                window_end=T + (i+1)*MIN, learning_state="fatigued")


def absent(student="student_test", start=T):
    return make_evidence(student_id=student, start=start, minutes=1, presence=0, absence_minutes=6)


def agent(config, dao, llm=None):
    return LearningAgent(config, dao=dao, llm=llm or ScriptedLLM([]), enable_semantic=False)


def test_no_face_and_partial_tail(config, dao):
    with patch("learning_agent.perception.pipeline.VideoSource") as src:
        video = src.return_value.open.return_value
        video.fps = 1
        video.total_frames = 305
        video.iter_frames.return_value = [Frame(i, i, T + timedelta(seconds=i), None) for i in range(305)]
        detector = Mock()
        detector.detect.return_value = []
        pipeline = PerceptionPipeline(config, detector=detector, landmark_extractor=Mock(), expression=Mock())
        windows = pipeline.run("sample")
    assert [w.window_seconds for w in windows] == [60]*5 + [5]
    assert [w.frames_total for w in windows] == [60]*5 + [5]
    assert windows[4].continuous_absence_minutes == 5
    tr = TriggerManager(config, dao, config.app.student_id)
    assert [tr.evaluate(w).reason for w in windows][4] == "absence_threshold"


def test_boundary_and_missing_intervals(config):
    w = WindowAccumulator("a", T, config.perception, SessionTracker())
    w.add_frame(False)
    w.session.update(T, False)
    following, finished = w.advance(T + 3*MIN)
    assert finished.window_end == T + MIN
    assert following.window_start == T + 3*MIN
    assert following.session.absence_start is None


def test_eye_timebase_and_carry(config):
    w = WindowAccumulator("a", T, config.perception, SessionTracker())
    w.add_frame(True)
    w.add_eye(EyeReading(0, 0, True), 59)
    w, previous = w.advance(T + MIN)
    assert previous.long_eye_closure_count == 0
    w.add_frame(True)
    w.add_eye(EyeReading(.3, 1, False), 1)
    evidence = w.build()
    assert evidence.long_eye_closure_count == 1
    assert evidence.avg_eye_closure_duration == 2


def test_eye_at_file_end(config):
    w = WindowAccumulator("a", T, config.perception, SessionTracker())
    w.add_eye(EyeReading(0, 0, True), 59)
    assert w.build().avg_eye_closure_duration == 1


def test_half_open_midnight(config, dao):
    dao.insert_evidence(absent())
    assert not dao.fetch_evidence("student_test", *day_bounds((T-MIN).date()))
    assert len(dao.fetch_evidence("student_test", *day_bounds(T.date()))) == 1


def test_cross_day_apportion(config, dao):
    dao.insert_evidence(absent(start=T-MIN/2))
    agent(config, dao).analyze()
    for day in [(T-MIN).date(), T.date()]:
        lo, hi = day_bounds(day)
        data = StatisticsTool(dao, config).run("aggregate", "student_test", start=lo, end=hi).data
        assert data["span_minutes"] == .5
        assert data["state_minutes"]["absent"] == .5


def test_event_gaps_and_ids(config, dao):
    b = EventBuilder()
    assert b.build("a", [state(0), state(60)]) == []
    for sid in ["a", "b"]:
        ev = b.build(sid, [state(i) for i in range(3)])[0]
        dao.insert_event(ev)
    assert [len(dao.list_events(s)) for s in ("a", "b")] == [1, 1]
    assert not MemoryTool(dao, None, config).run("b", "event_detail",
        event_id=dao.list_events("a")[0]["event_id"]).ok


def test_temporal_vector_filter(config, dao, tmp_path):
    sem = SemanticMemory(tmp_path / "index", embedder=HashEmbedding())
    for first in [0, 60]:
        event = EventBuilder().build("a", [state(i+first) for i in range(3)])[0]
        sem.add_event(event)
        dao.insert_event(event)
    sem.add_report("a", "2026-01-02", "疲劳")
    config.memory.similarity_threshold = -1
    result = MemoryTool(dao, sem, config).run("a", "similar_event",
        start=T+5*MIN, query_text="疲劳")
    assert result.ok and result.data["count"] == 1
    assert result.data["events"][0]["metadata"]["start_time"] == "00:00"


def test_concurrent_replay(config, dao):
    evidence = absent()
    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(dao.insert_evidence, [evidence]*4))) == 1
        a = agent(config, dao)
        list(pool.map(lambda _: a.analyze(), range(4)))
    assert len(dao.fetch_student_states(config.app.student_id)) == 1


def test_transaction_rolls_back(config, dao):
    dao.insert_evidence(absent())
    with patch.object(dao, "insert_agent_run", side_effect=RuntimeError("disk")):
        with pytest.raises(RuntimeError):
            agent(config, dao).analyze()
    assert dao.fetch_student_states("student_test") == []


def test_runner_ownership(config, dao):
    fake = Mock()
    def feed(*args, **kwargs):
        ev = absent("b")
        kwargs["on_window"](ev)
        return [ev]
    fake.run.side_effect = feed
    SessionRunner(config, agent(config, dao), fake).run("dummy", student_id="b")
    assert len(dao.fetch_student_states("b")) == 1
    assert not dao.fetch_student_states("student_test")


def test_upload_ownership_and_cooldown(config, dao):
    jobs = JobManager(config, dao)
    jobs._agent = agent(config, dao, ScriptedLLM([valid_analysis()]))
    job = Job("test", "b", "fake", True)
    def feed(*args, **kwargs):
        rows = [make_evidence("b", T+i*MIN, minutes=1) for i in range(3)]
        for row in rows:
            kwargs["on_window"](row)
        return rows
    with patch("learning_agent.api.jobs.PerceptionPipeline") as pp:
        pp.return_value.run.side_effect = feed
        jobs._run(job)
    assert job.status == "done"
    assert len(job.analyses) == len(dao.fetch_student_states("b")) == 1


def test_missing_window_never_uses_another(config, dao):
    dao.insert_evidence(absent())
    result = agent(config, dao).analyze((T+MIN).isoformat(), (T+2*MIN).isoformat())
    assert result["validation_status"] == "no_data"
    assert not dao.fetch_student_states("student_test")


@pytest.mark.parametrize("refs", [[], ["visual.eye_closed_ratio"]])
def test_wrong_evidence_numbers(refs):
    raw = valid_analysis(evidence=["闭眼比例99%"], evidence_refs=refs)
    result = SchemaValidator(["visual.eye_closed_ratio"]).validate(
        raw, {"visual_evidence": {"eye_closed_ratio": .01}})
    assert result.status == "retry"


def test_report_swapped_units():
    stats = {"presence_minutes": 90, "absence_minutes": 30}
    assert validate_report_payload({"summary": "在岗30分钟，离岗90分钟", "referenced_numbers": stats}, stats)


def test_model_exception_template_and_audit(config, dao):
    dao.insert_evidence(absent())
    llm = Mock()
    llm.complete.side_effect = RuntimeError("unavailable")
    assert "模板降级" in agent(config, dao, llm).report(T.date().isoformat())
    with sqlite3.connect(dao.db_path) as db:
        tools, retries = db.execute("SELECT tool_calls, retry_count FROM agent_run").fetchone()
        assert len(json.loads(tools)) == 3 and retries == 1


def test_evaluation_is_read_only(config, dao):
    dao.insert_evidence(absent())
    agent(config, dao).analyze(persist=False)
    assert not dao.fetch_student_states("student_test")


def test_basic_auth_origin_and_scope(config, monkeypatch):
    monkeypatch.setenv("LEARNING_AGENT_PASSWORD", "demo-pass")
    with TestClient(create_app(config)) as client:
        assert client.get("/api/status").status_code == 401
        client.auth = ("agent", "demo-pass")
        assert client.get("/api/status").status_code == 200
        assert client.get("/api/status?student=b").status_code == 403
        assert client.get("/api/status", headers={"origin":"https://elsewhere.invalid"}).status_code == 403
        assert client.get("/api/report?date=bad").status_code == 422


def test_bad_video_cleaned_up(config, tmp_path):
    with TestClient(create_app(config), base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        r = client.post("/api/jobs", files={"file":("clip.mp4", b"invalid", "video/mp4")})
        assert r.status_code == 422
        assert not list((tmp_path/"uploads").iterdir())


def test_overlapping_windows_are_not_counted_twice(config, dao):
    dao.insert_evidence(absent())
    with pytest.raises(ValueError):
        dao.insert_evidence(absent(start=T+MIN/2))
    with pytest.raises(ValueError):
        dao.insert_evidence(make_evidence(start=T, minutes=1))
    assert dao.count_evidence("student_test") == 1


def test_no_empty_report_and_no_get_side_effects(config):
    with TestClient(create_app(config), base_url="http://localhost", client=("127.0.0.1", 51000)) as client:
        assert client.get("/api/report?generate=true").status_code == 405
        assert not client.post("/api/report").json()["generated"]
        assert not client.get("/api/report").json()["exists"]


def test_report_rejects_stale_snapshot(config, dao):
    dao.insert_evidence(absent())
    def responder(system, user):
        dao.insert_evidence(absent(start=T+MIN))
        return json.dumps({"summary":"记录有变化"})
    output = agent(config, dao, ScriptedLLM(responder=responder)).report(T.date().isoformat())
    assert "重新生成" in output
    assert dao.get_daily_summary("student_test", T.date()) is None


def test_ws_cross_student_rejected(config):
    from starlette.websockets import WebSocketDisconnect
    with TestClient(create_app(config), base_url="http://localhost", client=("127.0.0.1", 51000)) as client:
        with client.websocket_connect("ws://localhost/ws/live") as ws:
            ws.send_json({"type":"start", "student":"other"})
            with pytest.raises(WebSocketDisconnect) as info:
                ws.receive_json()
            assert info.value.code == 1008


def test_ws_midnight_uses_saved_date(config, dao):
    from learning_agent.api.jobs import JobManager
    from learning_agent.api import live
    import cv2
    import numpy as np
    ev = absent(start=T-MIN/2)
    session = Mock(student_id=config.app.student_id, window_seconds=60)
    session.process.return_value = {"type":"frame", "completed":{
        **ev.prompt_payload(), "evidence":ev.model_dump(mode="json")}}
    a = agent(config, dao)
    with patch.object(live, "LiveSession", return_value=session), patch.object(JobManager, "get_agent", return_value=a):
        with TestClient(create_app(config), base_url="http://localhost", client=("127.0.0.1", 51000)) as client:
            with client.websocket_connect("ws://localhost/ws/live") as ws:
                ws.send_json({"type":"start"})
                assert ws.receive_json()["type"] == "ready"
                ws.send_bytes(cv2.imencode(".jpg", np.zeros((8,8,3), dtype=np.uint8))[1].tobytes())
                assert ws.receive_json()["type"] == "frame"
                assert ws.receive_json()["type"] == "analysis_pending"
                assert ws.receive_json()["status"] == "deterministic"
    assert dao.latest_student_state(config.app.student_id)["window_start"] == ev.window_start.isoformat()


def test_question_date_and_advice_are_separate(config, dao):
    from datetime import date
    day = date.today() - timedelta(days=1)
    dao.insert_evidence(absent(start=datetime.combine(day, datetime.min.time())))
    response = agent(config, dao, ScriptedLLM(["{}", "今天学习999分钟，建议适当休息。"])).ask("昨天在岗多久？")
    assert day.isoformat() in response and "建议适当休息" in response
    assert "999" not in response and "今天" not in response
