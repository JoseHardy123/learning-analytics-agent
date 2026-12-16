"""Pluggable facial-expression backends.

Default: HSEmotion (EfficientNet-B0, 8 classes) applied per sampled frame; the
window aggregator averages class probabilities without modelling motion.
The ``s2d`` backend is a deliberate hook for the paper's dynamic model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import PerceptionConfig
from ..logging import get_logger
from ..schemas import EXPRESSION_LABELS

log = get_logger("perception.expression")


class ExpressionBackend(Protocol):
    name: str

    def predict(self, face_bgr: np.ndarray) -> dict[str, float]:
        """Return a probability distribution over ``EXPRESSION_LABELS``."""
        ...

    def close(self) -> None: ...


class HSEmotionBackend:
    """HSEmotion EfficientNet-B0 (8-class) exported to ONNX.

    We run the ONNX export rather than the PyPI package: the package unpickles a
    timm module whose internals are pinned to an old timm release, while the ONNX
    graph is stable and faster on CPU.
    """

    name = "hsemotion"
    size = 224
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str | Path, device: str = "cpu"):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"HSEmotion ONNX model not found: {path}; "
                "run `python scripts/download_models.py`"
            )
        self.session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.classes = list(EXPRESSION_LABELS)
        log.info("HSEmotion(ONNX) backend ready: %s", path.name)

    def predict(self, face_bgr: np.ndarray) -> dict[str, float]:
        import cv2

        if face_bgr is None or face_bgr.size == 0:
            return {k: 1.0 / len(EXPRESSION_LABELS) for k in EXPRESSION_LABELS}
        image = cv2.resize(face_bgr, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        tensor = (image.astype(np.float32) / 255.0 - self.mean) / self.std
        blob = np.transpose(tensor, (2, 0, 1))[None]
        logits = self.session.run(None, {self.input_name: blob})[0].reshape(-1)
        shifted = np.exp(logits - np.max(logits))
        probs = shifted / shifted.sum()
        out = {k: 0.0 for k in EXPRESSION_LABELS}
        for label, value in zip(self.classes, probs):
            if label in out:
                out[label] = float(value)
        total = sum(out.values())
        if total <= 0:
            return {k: 1.0 / len(EXPRESSION_LABELS) for k in EXPRESSION_LABELS}
        return {k: v / total for k, v in out.items()}

    def close(self) -> None:  # nothing to release
        return None


class S2DBackend:
    """Placeholder for the landmark-aware dynamic FER model (MSA-LMC/S2D).

    Wire the official checkpoint here when weights are available; the rest of
    the pipeline only depends on ``ExpressionBackend``.
    """

    name = "s2d"

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "S2D weights are not bundled. Implement S2DBackend.predict() against "
            "MSA-LMC/S2D, or use perception.expression_backend=hsemotion."
        )

    def predict(self, face_bgr: np.ndarray) -> dict[str, float]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        return None


class StubExpressionBackend:
    """Deterministic backend used by tests and offline sanity checks."""

    name = "stub"

    def predict(self, face_bgr: np.ndarray) -> dict[str, float]:
        if face_bgr is None or face_bgr.size == 0:
            return {k: 1.0 / len(EXPRESSION_LABELS) for k in EXPRESSION_LABELS}
        brightness = float(np.mean(face_bgr)) / 255.0
        out = {k: 1.0 / len(EXPRESSION_LABELS) for k in EXPRESSION_LABELS}
        out["neutral"] = 0.4 + 0.2 * (1 - brightness)
        out["sadness"] = 0.15 + 0.3 * brightness
        total = sum(out.values())
        return {k: v / total for k, v in out.items()}

    def close(self) -> None:
        return None


def build_expression_backend(cfg: PerceptionConfig, project_root: Path) -> ExpressionBackend:
    backend = cfg.expression_backend.lower()
    if backend == "hsemotion":
        return HSEmotionBackend(project_root / cfg.expression_onnx)
    if backend == "stub":
        return StubExpressionBackend()
    if backend == "s2d":
        return S2DBackend()
    raise ValueError(f"unknown expression backend: {cfg.expression_backend}")
