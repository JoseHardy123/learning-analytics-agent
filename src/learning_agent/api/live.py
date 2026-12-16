"""Live per-frame inference shared by the WebSocket endpoint and tests.

Transport-agnostic on purpose: ``LiveSession.process`` takes a BGR frame and
returns a JSON-able annotation, so it can be unit-tested without a browser and
reused by any future streaming transport (WebRTC, RTSP relay, ...).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT, AppConfig
from ..logging import get_logger
from ..perception.align import crop_square, norm_crop
from ..perception.detector import Detector, build_detector
from ..perception.expression import ExpressionBackend, build_expression_backend
from ..perception.eye_state import read_eye_state
from ..perception.head_pose import estimate_head_pose
from ..perception.landmarks import LandmarkExtractor
from ..perception.window import SessionTracker, WindowAccumulator
from ..schemas import EXPRESSION_LABELS

log = get_logger("api.live")

@dataclass
class _Models:
    """Heavy models are stateless; share them across connections."""

    detector: Detector | None = None
    landmarker: LandmarkExtractor | None = None
    expression: ExpressionBackend | None = None
    key: tuple | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


_MODELS = _Models()
_MODEL_INIT_LOCK = threading.Lock()


def get_models(config: AppConfig) -> _Models:
    pcfg = config.perception
    key = (pcfg.detector, pcfg.detector_onnx, pcfg.yunet_onnx, pcfg.face_conf_threshold,
           pcfg.mediapipe_task, pcfg.expression_backend, pcfg.expression_onnx)
    global _MODELS
    with _MODEL_INIT_LOCK:
        if _MODELS.key != key:
            _MODELS = _Models(key=key)
        if _MODELS.detector is None:
            _MODELS.detector = build_detector(pcfg, PROJECT_ROOT)
        if _MODELS.landmarker is None:
            _MODELS.landmarker = LandmarkExtractor(PROJECT_ROOT / pcfg.mediapipe_task)
        if _MODELS.expression is None:
            _MODELS.expression = build_expression_backend(pcfg, PROJECT_ROOT)
        return _MODELS


def _pick_face(detections, min_size: float):
    if not detections:
        return None
    candidates = [d for d in detections if d.size >= min_size]
    if not candidates:
        return None
    return max(candidates, key=lambda d: (d.score, d.size))


class LiveSession:
    """Stateful per-connection session: frames in, annotations out."""

    def __init__(
        self,
        config: AppConfig,
        student_id: str | None = None,
        window_seconds: float | None = None,
        detector: Detector | None = None,
        landmarker: LandmarkExtractor | None = None,
        expression: ExpressionBackend | None = None,
    ):
        self.config = config
        self.student_id = student_id or config.app.student_id
        self.window_seconds = float(window_seconds or config.perception.window_seconds)

        if detector is not None and landmarker is not None and expression is not None:
            self.detector = detector
            self.landmarker = landmarker
            self.expression = expression
            self._models = None
        else:
            self._models = get_models(config)
            self.detector = self._models.detector
            self.landmarker = self._models.landmarker
            self.expression = self._models.expression

        pcfg = config.perception
        self._pcfg = pcfg
        self.session = SessionTracker(pcfg.study_gap_minutes)
        self.accumulator = self._new_accumulator(datetime.now())
        self._expression_interval = 1.0 / max(pcfg.expression_fps, 0.1)
        self._last_expression_ts = 0.0
        self._started = time.time()
        self.frames_processed = 0
        self.windows_completed = 0

    # ------------------------------------------------------------------ utils
    def _new_accumulator(self, start: datetime) -> WindowAccumulator:
        cfg = self._pcfg.model_copy(
            update={"window_seconds": self.window_seconds}
        )
        return WindowAccumulator(self.student_id, start, cfg, self.session)

    @property
    def window_progress(self) -> float:
        elapsed = (datetime.now() - self.accumulator.window_start).total_seconds()
        return max(0.0, min(1.0, elapsed / self.window_seconds))

    # ---------------------------------------------------------------- process
    def process(self, frame: np.ndarray, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now()
        started = time.perf_counter()
        self.frames_processed += 1

        # Anchor the first window to the first frame's clock (tests inject it).
        if self.accumulator.frames_total == 0:
            self.accumulator.window_start = now
            self.accumulator.window_end = now + timedelta(seconds=self.window_seconds)

        self.accumulator, evidence = self.accumulator.advance(now)
        with _lock_for(self):
            detection = _pick_face(
                self.detector.detect(frame), self._pcfg.min_face_size
            )
            present = detection is not None
            self.session.update(now, present)
            self.accumulator.add_frame(present)

            payload: dict[str, Any] = {
                "type": "frame",
                "present": present,
                "frame": self.frames_processed,
                "window_progress": round(self.window_progress, 3),
                "window": {
                    "start": self.accumulator.window_start.strftime("%H:%M:%S"),
                    "seconds": self.window_seconds,
                },
            }

            if present:
                landmarks = self.landmarker.extract(frame, detection.bbox)
                self.accumulator.add_face_quality(detection.score, landmarks.ok)

                pose = None
                eye = None
                if landmarks.ok and landmarks.landmarks is not None:
                    pose = estimate_head_pose(
                        landmarks.landmarks,
                        (frame.shape[1], frame.shape[0]),
                    )
                    self.accumulator.add_pose(pose)
                    eye = read_eye_state(
                        landmarks, ear_threshold=self._pcfg.eye_closed_ear
                    )
                    if eye is not None:
                        self.accumulator.add_eye(eye, (now - self.accumulator.window_start).total_seconds())

                if eye is None:
                    self.accumulator.long_closure.discard()
                expression = None
                if now.timestamp() - self._last_expression_ts >= self._expression_interval:
                    self._last_expression_ts = now.timestamp()
                    if detection.kps is not None and detection.kps.shape == (5, 2):
                        face_img = norm_crop(frame, detection.kps, out_size=224)
                    else:
                        face_img, _ = crop_square(frame, detection.bbox, margin=0.3)
                    distribution = self.expression.predict(face_img)
                    self.accumulator.add_expression(distribution)
                    top1 = max(distribution, key=distribution.get)
                    expression = {
                        "distribution": {k: round(distribution.get(k, 0.0), 3) for k in EXPRESSION_LABELS},
                        "top1": top1,
                        "top1_confidence": round(float(distribution.get(top1, 0.0)), 3),
                    }

                payload["face"] = {
                    "bbox": [round(float(v), 1) for v in detection.bbox],
                    "score": round(float(detection.score), 3),
                }
                if pose is not None and pose.ok:
                    payload["head_pose"] = {
                        "pitch": round(pose.pitch, 1),
                        "yaw": round(pose.yaw, 1),
                        "roll": round(pose.roll, 1),
                    }
                if eye is not None:
                    payload["eye"] = {
                        "ear": round(eye.ear, 3),
                        "closed": eye.closed,
                        "openness": round(eye.openness, 3),
                    }
                if expression is not None:
                    payload["expression"] = expression

            completed = None
            if evidence is not None:
                completed = evidence.prompt_payload()
                completed["quality"] = evidence.quality.value
                # full record so the caller can persist it into SQLite
                completed["evidence"] = evidence.model_dump(mode="json")
                self.windows_completed += 1
                payload["window_progress"] = 0.0
            payload["completed"] = completed
            payload["window_stats"] = self.snapshot()
            payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)

        return payload

    def snapshot(self) -> dict[str, Any]:
        """Partial window metrics for the UI's live counters."""
        acc = self.accumulator
        poses = acc.poses
        eyes = acc.eyes
        return {
            "frames": acc.frames_total,
            "with_face": acc.frames_with_face,
            "presence_ratio": round(acc.frames_with_face / acc.frames_total, 3)
            if acc.frames_total
            else 0.0,
            "eye_closed_ratio": round(acc.closed_samples / len(eyes), 3) if eyes else 0.0,
            "head_down_ratio": round(
                sum(1 for p in poses if p.pitch > self._pcfg.head_down_pitch)
                / len(poses),
                3,
            )
            if poses
            else 0.0,
            "expr_samples": len(acc.expression_samples),
            "window_progress": round(self.window_progress, 3),
            "study_minutes": round(
                self.session.study_minutes(datetime.now()), 1
            ),
        }

    def reset(self) -> None:
        self.session = SessionTracker(self._pcfg.study_gap_minutes)
        self.accumulator = self._new_accumulator(datetime.now())
        self._last_expression_ts = 0.0
        self.frames_processed = 0
        self.windows_completed = 0


def _lock_for(session: LiveSession) -> threading.Lock:
    """Serialise model calls across connections (MediaPipe/ORT are not re-entrant)."""
    models = session._models
    if models is None:
        return _STUB_LOCK
    return models.lock


_STUB_LOCK = threading.Lock()

@dataclass
class LiveAnalysisStore:
    """In-process ring buffer of recent live analyses.

    The WebSocket push is best-effort (the user may stop the camera while the
    LLM is still generating); the store keeps the result so the page can fetch
    it on reconnect / refresh instead of losing it.
    """

    maxlen: int = 20
    _items: deque = field(default_factory=lambda: deque(maxlen=20))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self._items = deque(maxlen=self.maxlen)

    def add(self, item: dict[str, Any]) -> None:
        with self._lock:
            self._items.append(item)

    def recent(
        self, limit: int = 10, student_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._items)
        if student_id:
            items = [item for item in items if item.get("student_id") == student_id]
        return items[-limit:][::-1]
