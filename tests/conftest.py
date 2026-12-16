from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta

import pytest

from learning_agent.config import AppConfig
from learning_agent.memory.dao import LearningDAO
from learning_agent.schemas import ExpressionDistribution, VisualEvidence


@pytest.fixture
def config(tmp_path) -> AppConfig:
    cfg = AppConfig()
    cfg.app.student_id = "student_test"
    cfg.memory.sqlite_path = str(tmp_path / "test.db")
    cfg.memory.chroma_path = str(tmp_path / "chroma")
    cfg.perception.window_seconds = 60.0
    cfg.trigger.periodic_minutes = 10.0
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def dao(config) -> LearningDAO:
    return LearningDAO(config.resolve_path(config.memory.sqlite_path))


def make_evidence(
    student_id: str = "student_test",
    start: datetime | None = None,
    minutes: int = 60,
    presence: float = 0.95,
    eye_closed: float = 0.1,
    head_down: float = 0.2,
    pitch: float = 10.0,
    expression: dict | None = None,
    study_minutes: float = 30.0,
    absence_minutes: float = 0.0,
) -> VisualEvidence:
    start = start or datetime.combine(date.today(), time(9, 0))
    end = start + timedelta(minutes=minutes)
    distribution = ExpressionDistribution(**(expression or {"neutral": 0.7, "sadness": 0.2}))
    return VisualEvidence(
        student_id=student_id,
        window_start=start,
        window_end=end,
        window_seconds=float(minutes * 60),
        frames_total=300,
        frames_with_face=int(300 * presence),
        expression_frames=int(120 * presence),
        presence_ratio=presence,
        face_valid_ratio=presence * 0.95,
        avg_face_confidence=0.9 if presence > 0.5 else 0.2,
        expression_distribution=distribution,
        top1_expression=distribution.top1()[0],
        top1_expression_confidence=distribution.top1()[1],
        avg_head_pitch=pitch,
        avg_head_yaw=5.0,
        avg_head_roll=2.0,
        head_down_ratio=head_down,
        head_away_ratio=0.05,
        eye_closed_ratio=eye_closed,
        long_eye_closure_count=int(eye_closed > 0.3),
        avg_eye_closure_duration=1.8 if eye_closed > 0.3 else 0.0,
        continuous_study_minutes=study_minutes,
        continuous_absence_minutes=absence_minutes,
    )


def seed_windows(
    dao: LearningDAO,
    count: int = 6,
    day: date | None = None,
    hour: int = 9,
    **kwargs,
) -> list[VisualEvidence]:
    day = day or date.today()
    base = datetime.combine(day, time(hour, 0))
    windows = []
    for i in range(count):
        start = base + timedelta(minutes=60 * i)
        evidence = make_evidence(start=start, **kwargs)
        dao.insert_evidence(evidence)
        windows.append(evidence)
    return windows


class ScriptedLLM:
    """Deterministic stand-in for ``LocalQwenChatModel``."""

    def __init__(self, replies: list[str] | None = None, responder=None):
        self.replies = list(replies or [])
        self.responder = responder
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, max_new_tokens: int | None = None):
        self.calls.append((system, user))
        if self.responder is not None:
            text = self.responder(system, user)
        elif self.replies:
            text = self.replies.pop(0)
        else:
            text = "{}"

        class _Message:
            content = text
            response_metadata = {"raw": text}

        return _Message()


def valid_analysis(**overrides) -> str:
    payload = {
        "expression_state": "neutral_negative",
        "expression_confidence": 0.6,
        "learning_state": "fatigued",
        "learning_state_confidence": 0.8,
        "evidence": ["闭眼比例高于基线", "连续学习时间较长"],
        "evidence_refs": ["visual.eye_closed_ratio", "visual.continuous_study_minutes"],
        "suggestion": "建议休息 10 分钟",
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)
