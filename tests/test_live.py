"""Live session + upload API tests (stub models, no GPU / no browser)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from learning_agent.api.live import LiveSession
from learning_agent.perception.detector import FaceDetection
from learning_agent.perception.landmarks import LandmarkResult
from learning_agent.schemas import EXPRESSION_LABELS


class FakeDetector:
    name = "fake"

    def __init__(self, present: bool = True):
        self.present = present

    def detect(self, image):
        if not self.present:
            return []
        return [
            FaceDetection(
                bbox=np.array([10.0, 20.0, 110.0, 140.0], dtype=np.float32),
                score=0.95,
                kps=np.array(
                    [[40, 60], [80, 60], [60, 85], [45, 110], [75, 110]],
                    dtype=np.float32,
                ),
            )
        ]


class FakeLandmarker:
    def __init__(self):
        self.calls = 0

    def extract(self, image, bbox, margin=0.35):
        self.calls += 1
        points = np.zeros((478, 2), dtype=np.float32)
        return LandmarkResult(ok=True, landmarks=points, blendshapes={})


class FakeExpression:
    name = "fake"

    def predict(self, face_bgr):
        return {label: (0.6 if label == "neutral" else 0.4 / 7) for label in EXPRESSION_LABELS}

    def close(self):
        return None


def make_session(config, present: bool = True, window_seconds: float = 20.0):
    return LiveSession(
        config,
        student_id="student_test",
        window_seconds=window_seconds,
        detector=FakeDetector(present),
        landmarker=FakeLandmarker(),
        expression=FakeExpression(),
    )


def test_frame_annotation_shape(config):
    session = make_session(config)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    payload = session.process(frame, now=datetime(2026, 12, 15, 9, 0, 0))

    assert payload["type"] == "frame"
    assert payload["present"] is True
    assert payload["face"]["score"] == 0.95
    assert payload["face"]["bbox"] == [10.0, 20.0, 110.0, 140.0]
    # the UI only draws a box; landmarks stay server-side
    assert "landmarks" not in payload
    assert "kps" not in payload["face"]
    assert payload["head_pose"]["pitch"] is not None
    assert payload["eye"]["ear"] >= 0
    assert payload["expression"]["top1"] == "neutral"
    assert payload["completed"] is None
    assert payload["window_stats"]["window_progress"] >= 0


def test_absent_frame_reports_no_face(config):
    session = make_session(config, present=False)
    payload = session.process(np.zeros((360, 640, 3), dtype=np.uint8))
    assert payload["present"] is False
    assert "face" not in payload


def test_window_completes_and_resets(config):
    session = make_session(config, window_seconds=20.0)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    start = datetime(2026, 12, 15, 9, 0, 0)

    first = session.process(frame, now=start)
    assert first["completed"] is None

    completed = session.process(frame, now=start + timedelta(seconds=21))
    evidence = completed["completed"]
    assert evidence is not None
    assert evidence["window"]["seconds"] == 20.0
    assert evidence["presence_ratio"] == 1.0
    assert evidence["evidence"]["window_start"].startswith("2026-12-15T09:00")
    assert session.windows_completed == 1
    assert completed["window_progress"] == 0.0


def test_reset_clears_counters(config):
    session = make_session(config)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    session.process(frame)
    session.process(frame)
    assert session.frames_processed == 2

    session.reset()
    assert session.frames_processed == 0
    assert session.windows_completed == 0


def test_analysis_store_keeps_recent_order():
    from learning_agent.api.live import LiveAnalysisStore

    store = LiveAnalysisStore(maxlen=3)
    for index in range(5):
        store.add({"window": f"10:0{index}", "status": "passed"})
    recent = store.recent(limit=2)
    assert [item["window"] for item in recent] == ["10:04", "10:03"]
    assert len(store.recent(limit=10)) == 3
