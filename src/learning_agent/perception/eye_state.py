"""Eye state from landmarks (EAR) fused with MediaPipe blendshapes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import LandmarkResult

# MediaPipe FaceMesh eye contours, ordered p1..p6 around the eye.
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]


@dataclass
class EyeReading:
    ear: float
    openness: float
    closed: bool


def eye_aspect_ratio(points: np.ndarray) -> float:
    """points: (6, 2) ordered around the eye."""
    p1, p2, p3, p4, p5, p6 = points[:6]
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / (2.0 * horizontal))


def read_eye_state(
    landmarks: LandmarkResult,
    ear_threshold: float = 0.20,
    blink_threshold: float = 0.5,
) -> EyeReading | None:
    if not landmarks.ok or landmarks.landmarks is None:
        return None
    left = eye_aspect_ratio(landmarks.points(LEFT_EYE_IDX))
    right = eye_aspect_ratio(landmarks.points(RIGHT_EYE_IDX))
    ear = (left + right) / 2.0

    blink = 0.0
    if landmarks.blendshapes:
        blink = max(
            landmarks.blendshapes.get("eyeBlinkLeft", 0.0),
            landmarks.blendshapes.get("eyeBlinkRight", 0.0),
        )
    openness = float(max(0.0, min(1.0, 1.0 - blink)))
    closed = ear < ear_threshold or blink > blink_threshold
    return EyeReading(ear=ear, openness=openness, closed=bool(closed))


class ClosureRunTracker:
    """Tracks contiguous closed-eye runs inside a window."""

    def __init__(self, long_seconds: float = 1.5):
        self.long_seconds = long_seconds
        self.count = 0
        self.durations: list[float] = []
        self._run_start: float | None = None
        self._counted = False

    def advance(self, timestamp: float) -> None:
        if (self._run_start is not None and not self._counted
                and timestamp - self._run_start >= self.long_seconds):
            self.count += 1
            self._counted = True

    def update(self, timestamp: float, closed: bool) -> None:
        self.advance(timestamp)
        if closed and self._run_start is None:
            self._run_start = timestamp
        elif not closed:
            self.finalize(timestamp)

    def finalize(self, timestamp: float) -> None:
        self.advance(timestamp)
        if self._run_start is not None:
            self.durations.append(max(0.0, timestamp - self._run_start))
        self.discard()

    def discard(self) -> None:
        self._run_start = None
        self._counted = False

    def next_window(self) -> None:
        self.count = 0
        self.durations.clear()

    @property
    def avg_duration(self) -> float:
        return float(np.mean(self.durations)) if self.durations else 0.0
