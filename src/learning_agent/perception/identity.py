"""Optional ArcFace identity matching (disabled by default for single-user setups)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..logging import get_logger

log = get_logger("perception.identity")


class ArcFaceIdentity:
    """Wraps the InsightFace w600k_r50 ONNX recognizer without the Cython package."""

    def __init__(self, model_path: str | Path, threshold: float = 0.35):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ArcFace model not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.threshold = threshold

    def embed(self, face_112_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            face_112_bgr,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        feat = self.session.run(None, {self.input_name: blob})[0].reshape(-1)
        norm = np.linalg.norm(feat) + 1e-9
        return feat / norm

    def match(self, embedding: np.ndarray, reference: np.ndarray) -> tuple[bool, float]:
        similarity = float(np.dot(embedding, reference))
        return similarity >= self.threshold, similarity


class IdentityStore:
    """Tiny JSON registry of enrolled embeddings (no DB write path needed)."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._data: dict[str, list[float]] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def enroll(self, student_id: str, embedding: np.ndarray) -> None:
        self._data[student_id] = [float(v) for v in embedding]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data), encoding="utf-8")

    def get(self, student_id: str) -> np.ndarray | None:
        values = self._data.get(student_id)
        return np.asarray(values, dtype=np.float32) if values else None