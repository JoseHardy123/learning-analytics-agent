"""End-to-end perception pipeline: video -> 60s ``VisualEvidence`` windows."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import PROJECT_ROOT, AppConfig
from ..logging import get_logger
from ..schemas import VisualEvidence
from .align import norm_crop
from .detector import Detector, FaceDetection, build_detector
from .expression import ExpressionBackend, build_expression_backend
from .head_pose import estimate_head_pose
from .identity import ArcFaceIdentity, IdentityStore
from .landmarks import LandmarkExtractor
from .video_source import VideoSource
from .window import SessionTracker, WindowAccumulator

log = get_logger("perception.pipeline")


class PerceptionPipeline:
    def __init__(
        self,
        config: AppConfig,
        project_root: Path | None = None,
        detector: Detector | None = None,
        landmark_extractor: LandmarkExtractor | None = None,
        expression: ExpressionBackend | None = None,
    ):
        self.cfg = config
        self.project_root = project_root or PROJECT_ROOT
        self._detector = detector
        self._landmarker = landmark_extractor
        self._expression = expression
        self._identity: ArcFaceIdentity | None = None
        self._identity_store: IdentityStore | None = None
        self._initialised = False

    # ----------------------------------------------------------------- init
    def _init_models(self) -> None:
        if self._initialised:
            return
        pcfg = self.cfg.perception
        if self._detector is None:
            self._detector = build_detector(pcfg, self.project_root)
        if self._landmarker is None:
            self._landmarker = LandmarkExtractor(self.project_root / pcfg.mediapipe_task)
        if self._expression is None:
            self._expression = build_expression_backend(pcfg, self.project_root)
        if pcfg.identity_enabled and self._identity is None:
            try:
                self._identity = ArcFaceIdentity(
                    self.project_root / pcfg.arcface_onnx, pcfg.identity_threshold
                )
                self._identity_store = IdentityStore(self.project_root / "data" / "identities.json")
            except FileNotFoundError as exc:
                log.warning("identity disabled: %s", exc)
                self._identity = None
        self._initialised = True

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
        if self._expression is not None:
            self._expression.close()

    # ------------------------------------------------------------------ run
    def run(
        self,
        source: str | int,
        student_id: str | None = None,
        start_wall_time: datetime | None = None,
        on_window: Callable[[VisualEvidence], None] | None = None,
        max_seconds: float | None = None,
    ) -> list[VisualEvidence]:
        self._init_models()
        assert self._detector is not None
        assert self._landmarker is not None
        assert self._expression is not None

        pcfg = self.cfg.perception
        student_id = student_id or self.cfg.app.student_id
        detect_interval = 1.0 / max(pcfg.detect_fps, 0.1)
        expr_interval = 1.0 / max(pcfg.expression_fps, 0.1)

        video = VideoSource(source, start_wall_time=start_wall_time).open()
        log.info(
            "perception start: source=%s fps=%.1f size=%dx%d windows=%.0fs",
            source,
            video.fps,
            video.width,
            video.height,
            pcfg.window_seconds,
        )

        session = SessionTracker(pcfg.study_gap_minutes)
        accumulator: WindowAccumulator | None = None
        evidences: list[VisualEvidence] = []

        last_end = None
        next_detect_ts = 0.0
        next_expr_ts = 0.0

        try:
            for frame in video.iter_frames():
                if max_seconds is not None and frame.timestamp > max_seconds:
                    break
                last_end = frame.wall_time + timedelta(seconds=1 / video.fps)
                if max_seconds is not None:
                    last_end = min(last_end, frame.wall_time + timedelta(seconds=max_seconds - frame.timestamp))
                if frame.timestamp + 1e-8 < next_detect_ts and (accumulator is None or not accumulator.is_full(frame.wall_time)):
                    continue
                next_detect_ts = frame.timestamp + detect_interval

                if accumulator is None:
                    accumulator = WindowAccumulator(
                        student_id, frame.wall_time, pcfg, session
                    )

                accumulator, completed = accumulator.advance(frame.wall_time)
                if completed:
                    self._emit(completed, evidences, on_window)
                detection = self._pick_face(self._detector.detect(frame.image))
                present = detection is not None
                session.update(frame.wall_time, present)
                accumulator.add_frame(present)

                if detection is None:
                    continue

                landmarks = self._landmarker.extract(frame.image, detection.bbox)
                accumulator.add_face_quality(detection.score, landmarks.ok)

                eye = None
                if landmarks.ok and landmarks.landmarks is not None:
                    pose = estimate_head_pose(
                        landmarks.landmarks, (frame.image.shape[1], frame.image.shape[0])
                    )
                    accumulator.add_pose(pose)
                    from .eye_state import read_eye_state

                    eye = read_eye_state(
                        landmarks, ear_threshold=pcfg.eye_closed_ear
                    )
                    if eye is not None:
                        accumulator.add_eye(eye, (frame.wall_time - accumulator.window_start).total_seconds())

                if not landmarks.ok or landmarks.landmarks is None or eye is None:
                    accumulator.long_closure.discard()

                if frame.timestamp >= next_expr_ts:
                    next_expr_ts = frame.timestamp + expr_interval
                    face_img = self._crop_for_expression(frame.image, detection)
                    accumulator.add_expression(self._expression.predict(face_img))

            if last_end is None:
                raise ValueError("视频没有可解码的帧")
            if (max_seconds is None and isinstance(video.total_frames, int)
                    and video.total_frames and frame.index + 2 < video.total_frames):
                raise ValueError("视频解码提前结束，文件可能损坏")
            if accumulator is not None and accumulator.frames_total:
                end = min(last_end, accumulator.window_end)
                if end > accumulator.window_start:
                    self._emit(accumulator.build(end), evidences, on_window)
        finally:
            video.release()

        log.info("perception done: %d windows", len(evidences))
        return evidences

    # --------------------------------------------------------------- helpers
    def _pick_face(self, detections: list[FaceDetection]) -> FaceDetection | None:
        if not detections:
            return None
        cfg = self.cfg.perception
        candidates = [d for d in detections if d.size >= cfg.min_face_size]
        if not candidates:
            return None
        return max(candidates, key=lambda d: (d.score, d.size))

    @staticmethod
    def _crop_for_expression(image: np.ndarray, detection: FaceDetection) -> np.ndarray:
        if detection.kps is not None and detection.kps.shape == (5, 2):
            return norm_crop(image, detection.kps, out_size=224)
        from .align import crop_square

        crop, _ = crop_square(image, detection.bbox, margin=0.3)
        return crop

    @staticmethod
    def _emit(
        evidence: VisualEvidence,
        bucket: list[VisualEvidence],
        callback: Callable[[VisualEvidence], None] | None,
    ) -> None:
        bucket.append(evidence)
        log.info(
            "window %s-%s presence=%.2f face_valid=%.2f top1=%s(%.2f) eye_closed=%.2f pitch=%.1f study=%.0fmin",
            evidence.window_start.strftime("%H:%M"),
            evidence.window_end.strftime("%H:%M"),
            evidence.presence_ratio,
            evidence.face_valid_ratio,
            evidence.top1_expression,
            evidence.top1_expression_confidence,
            evidence.eye_closed_ratio,
            evidence.avg_head_pitch,
            evidence.continuous_study_minutes,
        )
        if callback is not None:
            callback(evidence)


def analyze_video(
    config: AppConfig,
    source: str | int,
    student_id: str | None = None,
    on_window: Callable[[VisualEvidence], None] | None = None,
) -> list[VisualEvidence]:
    """Convenience helper used by the CLI and scripts."""
    pipeline = PerceptionPipeline(config)
    try:
        return pipeline.run(source, student_id=student_id, on_window=on_window)
    finally:
        pipeline.close()
