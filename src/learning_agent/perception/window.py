"""Window-level aggregation: per-frame observations -> one VisualEvidence."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from ..config import PerceptionConfig
from ..schemas import (
    EXPRESSION_LABELS,
    ExpressionDistribution,
    VisualEvidence,
)
from .eye_state import ClosureRunTracker, EyeReading
from .head_pose import HeadPose


class SessionTracker:
    """Continuous study / absence bookkeeping across windows."""

    def __init__(self, gap_minutes: float = 5.0):
        self.gap = timedelta(minutes=gap_minutes)
        self.closure: ClosureRunTracker | None = None
        self.study_start: datetime | None = None
        self.last_present: datetime | None = None
        self.absence_start: datetime | None = None

    def update(self, ts: datetime, present: bool) -> None:
        if not present and self.closure:
            self.closure.discard()
        if present:
            if (
                self.study_start is None
                or self.last_present is None
                or ts - self.last_present > self.gap
            ):
                self.study_start = ts
            self.last_present = ts
            self.absence_start = None
        else:
            if self.absence_start is None:
                self.absence_start = ts

    def study_minutes(self, now: datetime) -> float:
        if self.study_start is None:
            return 0.0
        end = self.last_present or now
        return max(0.0, (end - self.study_start).total_seconds() / 60.0)

    def absence_minutes(self, now: datetime) -> float:
        if self.absence_start is None:
            return 0.0
        return max(0.0, (now - self.absence_start).total_seconds() / 60.0)


class WindowAccumulator:
    def __init__(
        self,
        student_id: str,
        window_start: datetime,
        cfg: PerceptionConfig,
        session: SessionTracker,
    ):
        self.student_id = student_id
        self.window_start = window_start
        self.window_end = window_start + timedelta(seconds=cfg.window_seconds)
        self.cfg = cfg
        self.session = session

        self.frames_total = 0
        self.frames_with_face = 0
        self.valid_face_frames = 0
        self.face_scores: list[float] = []
        self.expression_samples: list[dict[str, float]] = []
        self.poses: list[HeadPose] = []
        self.eyes: list[EyeReading] = []
        self.closed_samples = 0
        if session.closure is None:
            session.closure = ClosureRunTracker(cfg.long_closure_seconds)
        self.long_closure = session.closure
        self.long_closure.next_window()

    # ---------------------------------------------------------------- inputs
    def add_frame(self, present: bool) -> None:
        self.frames_total += 1
        if present:
            self.frames_with_face += 1

    def add_face_quality(self, score: float, landmarks_ok: bool) -> None:
        self.face_scores.append(float(score))
        if score >= self.cfg.face_conf_threshold and landmarks_ok:
            self.valid_face_frames += 1

    def add_expression(self, distribution: dict[str, float]) -> None:
        self.expression_samples.append(distribution)

    def add_pose(self, pose: HeadPose) -> None:
        if pose.ok:
            self.poses.append(pose)

    def add_eye(self, reading: EyeReading, timestamp: float) -> None:
        self.eyes.append(reading)
        if reading.closed:
            self.closed_samples += 1
        # timestamp is seconds from this window's start, never a video offset.
        if not 0 <= timestamp < self.cfg.window_seconds:
            raise ValueError("eye sample outside window")
        self.long_closure.update(self.window_start.timestamp() + timestamp, reading.closed)

    # ----------------------------------------------------------------- build
    def is_full(self, now: datetime) -> bool:
        return now >= self.window_end

    def advance(self, now: datetime):
        """Close before adding the boundary frame. Never synthesize missing windows."""
        if not self.is_full(now):
            return self, None
        gap = (now - self.window_end).total_seconds()
        start = self.window_end + timedelta(
            seconds=(gap // self.cfg.window_seconds) * self.cfg.window_seconds
        )
        evidence = self.build(continuing=True) if self.frames_total else None
        if start > self.window_end:
            self.session.study_start = None
            self.session.last_present = None
            self.session.absence_start = None
            self.long_closure.discard()
        return WindowAccumulator(self.student_id, start, self.cfg, self.session), evidence

    def build(self, window_end: datetime | None = None, *, continuing=False) -> VisualEvidence:
        end = window_end or self.window_end
        if continuing:
            self.long_closure.advance(end.timestamp())
        else:
            self.long_closure.finalize(end.timestamp())

        presence_ratio = (
            self.frames_with_face / self.frames_total if self.frames_total else 0.0
        )
        face_valid_ratio = (
            self.valid_face_frames / self.frames_total if self.frames_total else 0.0
        )
        avg_face_conf = float(np.mean(self.face_scores)) if self.face_scores else 0.0

        distribution = self._aggregate_expression()
        top1_label, top1_conf = distribution.top1()

        if self.poses:
            pitch = np.array([p.pitch for p in self.poses])
            yaw = np.array([p.yaw for p in self.poses])
            roll = np.array([p.roll for p in self.poses])
            avg_pitch, avg_yaw, avg_roll = (
                float(pitch.mean()),
                float(yaw.mean()),
                float(roll.mean()),
            )
            head_down = float((pitch > self.cfg.head_down_pitch).mean())
            head_away = float((np.abs(yaw) > self.cfg.head_away_yaw).mean())
        else:
            avg_pitch = avg_yaw = avg_roll = 0.0
            head_down = head_away = 0.0

        eye_closed_ratio = (
            self.closed_samples / len(self.eyes) if self.eyes else 0.0
        )

        return VisualEvidence(
            student_id=self.student_id,
            window_start=self.window_start,
            window_end=end,
            window_seconds=(end - self.window_start).total_seconds(),
            frames_total=self.frames_total,
            frames_with_face=self.frames_with_face,
            expression_frames=len(self.expression_samples),
            presence_ratio=presence_ratio,
            face_valid_ratio=face_valid_ratio,
            avg_face_confidence=avg_face_conf,
            expression_distribution=distribution,
            top1_expression=top1_label,
            top1_expression_confidence=top1_conf,
            avg_head_pitch=avg_pitch,
            avg_head_yaw=avg_yaw,
            avg_head_roll=avg_roll,
            head_down_ratio=head_down,
            head_away_ratio=head_away,
            eye_closed_ratio=eye_closed_ratio,
            long_eye_closure_count=self.long_closure.count,
            avg_eye_closure_duration=self.long_closure.avg_duration,
            continuous_study_minutes=self.session.study_minutes(end),
            continuous_absence_minutes=self.session.absence_minutes(end),
        )

    def _aggregate_expression(self) -> ExpressionDistribution:
        if not self.expression_samples:
            return ExpressionDistribution()
        sums = {k: 0.0 for k in EXPRESSION_LABELS}
        for sample in self.expression_samples:
            for k in EXPRESSION_LABELS:
                sums[k] += float(sample.get(k, 0.0))
        count = len(self.expression_samples)
        return ExpressionDistribution(**{k: v / count for k, v in sums.items()})
