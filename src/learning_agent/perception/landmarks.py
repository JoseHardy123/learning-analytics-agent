"""Dense facial landmarks via MediaPipe FaceLandmarker (478 points + blendshapes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..logging import get_logger
from .align import crop_square

log = get_logger("perception.landmarks")


@dataclass
class LandmarkResult:
    ok: bool
    landmarks: np.ndarray | None = None  # (478, 2) in full-frame pixel coords
    blendshapes: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def points(self, indices: list[int]) -> np.ndarray:
        assert self.landmarks is not None
        return self.landmarks[np.asarray(indices, dtype=np.int64)]


class LandmarkExtractor:
    """Runs the landmarker on a square crop around a detected face."""

    def __init__(self, task_path: str | Path, num_faces: int = 1):
        path = Path(task_path)
        if not path.exists():
            raise FileNotFoundError(
                f"MediaPipe landmark task not found: {path}; "
                "run `python scripts/download_models.py`"
            )
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self._mp = mp
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=RunningMode.IMAGE,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._available = True

    def extract(self, image: np.ndarray, bbox: np.ndarray, margin: float = 0.35) -> LandmarkResult:
        crop, (left, top, size, _) = crop_square(image, bbox, margin)
        if crop.size == 0:
            return LandmarkResult(ok=False, error="empty crop")
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        try:
            result = self.landmarker.detect(mp_image)
        except Exception as exc:  # pragma: no cover - backend specific
            return LandmarkResult(ok=False, error=f"{type(exc).__name__}: {exc}")

        if not result.face_landmarks:
            return LandmarkResult(ok=False, error="no landmark")

        lm = result.face_landmarks[0]
        pts = np.array([[p.x * size + left, p.y * size + top] for p in lm], dtype=np.float32)

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                blendshapes[category.category_name] = float(category.score)
        return LandmarkResult(ok=True, landmarks=pts, blendshapes=blendshapes)

    def close(self) -> None:
        try:
            self.landmarker.close()
        except Exception:
            pass