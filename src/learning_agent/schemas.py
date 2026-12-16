"""Structured data contracts shared by every module.

Design rule: the perception layer only produces *observations*, never conclusions.
``VisualEvidence`` is the single boundary between vision and reasoning; anything
that needs to reach the LLM must be serialisable from here.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class LearningState(str, Enum):
    FOCUSED = "focused"
    NORMAL = "normal"
    DISTRACTED = "distracted"
    FATIGUED = "fatigued"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"


class ExpressionState(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEUTRAL_NEGATIVE = "neutral_negative"
    NEGATIVE = "negative"
    UNCERTAIN = "uncertain"


class EventType(str, Enum):
    FATIGUE = "fatigue"
    DISTRACTION = "distraction"
    ABSENCE = "absence"
    FOCUS = "focus"
    LONG_SESSION = "long_session"


class Quality(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# HSEmotion 8-class label set (lower-cased).
EXPRESSION_LABELS = (
    "anger",
    "contempt",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
)


class ExpressionDistribution(BaseModel):
    """Window-level probability distribution over the 8 expression classes."""

    neutral: float = 0.0
    happiness: float = 0.0
    sadness: float = 0.0
    surprise: float = 0.0
    fear: float = 0.0
    disgust: float = 0.0
    anger: float = 0.0
    contempt: float = 0.0

    @model_validator(mode="after")
    def _normalise(self) -> "ExpressionDistribution":
        total = sum(getattr(self, k) for k in EXPRESSION_LABELS)
        if total <= 0:
            return self
        for k in EXPRESSION_LABELS:
            setattr(self, k, round(getattr(self, k) / total, 4))
        return self

    def top1(self) -> tuple[str, float]:
        values = {k: getattr(self, k) for k in EXPRESSION_LABELS}
        if sum(values.values()) <= 0:
            return "neutral", 0.0
        label = max(values, key=values.get)
        return label, values[label]

    def negative_mass(self) -> float:
        return round(
            self.sadness + self.fear + self.disgust + self.anger + self.contempt, 4
        )


# --------------------------------------------------------------------------- #
# Visual evidence (60s window)
# --------------------------------------------------------------------------- #
class VisualEvidence(BaseModel):
    """Aggregated, structured observations for one time window.

    Field names mirror the design doc so ``evidence_refs`` produced by the LLM
    can be validated by dotted path (``visual.eye_closed_ratio``).
    """

    student_id: str = "student_001"
    window_start: datetime
    window_end: datetime
    window_seconds: float = 60.0

    # sampling / coverage
    frames_total: int = 0
    frames_with_face: int = 0
    expression_frames: int = 0

    # presence & evidence quality
    presence_ratio: float = 0.0
    face_valid_ratio: float = 0.0
    avg_face_confidence: float = 0.0

    # expression
    expression_distribution: ExpressionDistribution = Field(
        default_factory=ExpressionDistribution
    )
    top1_expression: str = "neutral"
    top1_expression_confidence: float = 0.0

    # head pose (degrees)
    avg_head_pitch: float = 0.0
    avg_head_yaw: float = 0.0
    avg_head_roll: float = 0.0
    head_down_ratio: float = 0.0
    head_away_ratio: float = 0.0

    # eye state
    eye_closed_ratio: float = 0.0
    long_eye_closure_count: int = 0
    avg_eye_closure_duration: float = 0.0

    # temporal state
    continuous_study_minutes: float = 0.0
    continuous_absence_minutes: float = 0.0

    # identity (optional)
    identity_confidence: float | None = None

    @field_validator(
        "presence_ratio",
        "face_valid_ratio",
        "avg_face_confidence",
        "top1_expression_confidence",
        "head_down_ratio",
        "head_away_ratio",
        "eye_closed_ratio",
    )
    @classmethod
    def _unit_interval(cls, v: float) -> float:
        return min(1.0, max(0.0, float(v)))

    @field_validator("long_eye_closure_count")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        return max(0, int(v))

    @property
    def quality(self) -> Quality:
        if self.face_valid_ratio >= 0.7 and self.avg_face_confidence >= 0.7:
            return Quality.HIGH
        if self.face_valid_ratio >= 0.4 and self.avg_face_confidence >= 0.5:
            return Quality.MEDIUM
        return Quality.LOW

    def prompt_payload(self) -> dict[str, Any]:
        """Compact, rounded payload handed to the LLM."""
        return {
            "student_id": self.student_id,
            "window": {
                "start": self.window_start.strftime("%H:%M:%S"),
                "end": self.window_end.strftime("%H:%M:%S"),
                "seconds": self.window_seconds,
            },
            "presence_ratio": round(self.presence_ratio, 3),
            "face_valid_ratio": round(self.face_valid_ratio, 3),
            "avg_face_confidence": round(self.avg_face_confidence, 3),
            "expression_distribution": {
                k: round(getattr(self.expression_distribution, k), 3)
                for k in EXPRESSION_LABELS
            },
            "expression_frames": self.expression_frames,
            "top1_expression": self.top1_expression,
            "top1_expression_confidence": round(self.top1_expression_confidence, 3),
            "avg_head_pitch": round(self.avg_head_pitch, 1),
            "avg_head_yaw": round(self.avg_head_yaw, 1),
            "avg_head_roll": round(self.avg_head_roll, 1),
            "head_down_ratio": round(self.head_down_ratio, 3),
            "head_away_ratio": round(self.head_away_ratio, 3),
            "eye_closed_ratio": round(self.eye_closed_ratio, 3),
            "long_eye_closure_count": self.long_eye_closure_count,
            "avg_eye_closure_duration": round(self.avg_eye_closure_duration, 2),
            "continuous_study_minutes": round(self.continuous_study_minutes, 1),
            "continuous_absence_minutes": round(self.continuous_absence_minutes, 1),
            "evidence_quality": self.quality.value,
        }


# --------------------------------------------------------------------------- #
# LLM analysis output
# --------------------------------------------------------------------------- #
class AnalysisResult(BaseModel):
    """Strict schema for the state-analysis task (validated, then persisted)."""

    expression_state: ExpressionState
    expression_confidence: float = Field(ge=0.0, le=1.0)
    learning_state: LearningState
    learning_state_confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(min_length=1, max_length=8)
    evidence_refs: list[str] = Field(default_factory=list, max_length=12)
    suggestion: str = Field(min_length=1, max_length=300)

    @field_validator("evidence", "evidence_refs")
    @classmethod
    def _strip(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]


class DailyReportPayload(BaseModel):
    """Structured content of a daily report before rendering to markdown."""

    summary: str
    highlights: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    referenced_numbers: dict[str, float] = Field(default_factory=dict)


class ToolPlan(BaseModel):
    """Router output for open-ended questions."""

    task_type: Literal["state_analysis", "daily_report", "open_question"] = "open_question"
    need_visual: bool = True
    need_statistics: bool = True
    need_history: bool = False
    need_similar_events: bool = False
    time_range: str = "today"
    reason: str = ""


# --------------------------------------------------------------------------- #
# Persistence records
# --------------------------------------------------------------------------- #
class StudentStateRecord(BaseModel):
    student_id: str
    timestamp: datetime
    learning_state: LearningState
    confidence: float
    expression_state: ExpressionState
    expression_confidence: float
    evidence: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    suggestion: str = ""
    trigger_type: str = "periodic"
    model_name: str = ""
    prompt_version: str = "v1"
    window_start: datetime | None = None
    window_end: datetime | None = None


class StateEvent(BaseModel):
    event_id: str
    student_id: str
    event_type: EventType
    start_time: datetime
    end_time: datetime
    duration_minutes: float
    summary: str
    evidence_snapshot: dict[str, Any] = Field(default_factory=dict)
    window_ids: list[int] = Field(default_factory=list)

    def to_document(self) -> str:
        return self.summary


class DailySummaryRecord(BaseModel):
    student_id: str
    report_date: date
    stats: dict[str, Any] = Field(default_factory=dict)
    report_md: str = ""
    report_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)


# --------------------------------------------------------------------------- #
# Tool envelope
# --------------------------------------------------------------------------- #
class ToolResult(BaseModel):
    """Uniform return envelope for every Agent tool."""

    tool: str
    ok: bool = True
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: int = 0
    refs: list[str] = Field(default_factory=list)
