"""Face detection: SCRFD-10G (ONNX) with an OpenCV YuNet fallback.

Both backends return 5 landmarks so downstream alignment is backend-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ..config import PerceptionConfig
from ..logging import get_logger

log = get_logger("perception.detector")


@dataclass
class FaceDetection:
    bbox: np.ndarray  # x1, y1, x2, y2
    score: float
    kps: np.ndarray | None  # (5, 2)

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(x2 - x1, y2 - y1))


class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray) -> list[FaceDetection]: ...


# --------------------------------------------------------------------------- #
# SCRFD
# --------------------------------------------------------------------------- #
def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1).reshape(-1, 5, 2)


def _nms(dets: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
    if len(dets) == 0:
        return []
    x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


class SCRFDDetector:
    """InsightFace SCRFD-10G in ONNX runtime (CPU)."""

    name = "scrfd"

    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"SCRFD model not found: {path}")
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_size = input_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.strides = (8, 16, 32)
        self.num_anchors = 2 if len(self.output_names) == 9 else 1
        self.output_map = self._resolve_outputs()
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _resolve_outputs(self) -> dict[int, dict[str, str]]:
        """Map stride -> {score, bbox, kps} output names.

        InsightFace exports name tensors numerically (``448``, ``471``…), so the
        layout is recovered from tensor shapes instead of names.
        """
        mapping: dict[int, dict[str, str]] = {}
        for output in self.session.get_outputs():
            shape = output.shape
            count = shape[0] if isinstance(shape[0], int) else None
            last = shape[-1] if isinstance(shape[-1], int) else None
            if count is None:
                continue
            kind = "bbox" if last == 4 else "kps" if last == 10 else "score"
            stride = int(round(self.input_size[1] / ((count / self.num_anchors) ** 0.5)))
            mapping.setdefault(stride, {})[kind] = output.name
        return mapping

    def _anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key in self._anchor_cache:
            return self._anchor_cache[key]
        centers = np.stack(
            np.mgrid[: height // stride, : width // stride][::-1], axis=-1
        ).astype(np.float32)
        centers = (centers * stride).reshape(-1, 2)
        if self.num_anchors > 1:
            centers = np.repeat(centers, self.num_anchors, axis=0)
        self._anchor_cache[key] = centers
        return centers

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        h, w = image.shape[:2]
        input_w, input_h = self.input_size
        det_scale = float(input_h) / max(h, w)
        if det_scale < 1.0:
            resized = cv2.resize(image, None, fx=det_scale, fy=det_scale)
        else:
            resized = image

        padded = np.zeros((input_h, input_w, 3), dtype=np.uint8)
        rh, rw = resized.shape[:2]
        padded[:rh, :rw] = resized

        blob = cv2.dnn.blobFromImage(
            padded, 1.0 / 128.0, (input_w, input_h), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(self.output_names, {self.input_name: blob})
        out_map = dict(zip(self.output_names, outs))

        scores_list, bboxes_list, kps_list = [], [], []
        for stride in self.strides:
            names = self.output_map.get(stride)
            if not names or "score" not in names or "bbox" not in names:
                continue
            scores = out_map[names["score"]].reshape(-1)
            bbox_preds = out_map[names["bbox"]].reshape(-1, 4) * stride
            anchor_centers = self._anchors(input_h, input_w, stride)
            if scores.size != anchor_centers.shape[0]:
                log.warning(
                    "anchor mismatch at stride %d: %d scores vs %d anchors",
                    stride,
                    scores.size,
                    anchor_centers.shape[0],
                )
                continue

            pos = np.where(scores >= self.det_thresh)[0]
            if pos.size == 0:
                continue
            bboxes = _distance2bbox(anchor_centers[pos], bbox_preds[pos])
            scores_list.append(scores[pos])
            bboxes_list.append(bboxes)

            if "kps" in names:
                kps_preds = out_map[names["kps"]].reshape(-1, 10) * stride
                kps_list.append(_distance2kps(anchor_centers[pos], kps_preds[pos]))

        if not scores_list:
            return []
        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list) / det_scale
        kps = np.concatenate(kps_list) / det_scale if kps_list else None

        keep = _nms(bboxes, scores, self.nms_thresh)
        results: list[FaceDetection] = []
        for i in keep:
            x1, y1, x2, y2 = bboxes[i][:4]
            results.append(
                FaceDetection(
                    bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                    score=float(scores[i]),
                    kps=kps[i].astype(np.float32) if kps is not None else None,
                )
            )
        return results


# --------------------------------------------------------------------------- #
# YuNet fallback
# --------------------------------------------------------------------------- #
class YuNetDetector:
    name = "yunet"

    def __init__(self, model_path: str | Path, det_thresh: float = 0.5):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"YuNet model not found: {path}")
        self.detector = cv2.FaceDetectorYN_create(
            str(path), "", (320, 320), det_thresh, 0.3, 5000
        )
        self._size: tuple[int, int] | None = None

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        h, w = image.shape[:2]
        if self._size != (w, h):
            self.detector.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        results = []
        for face in faces:
            x, y, fw, fh = face[:4]
            kps = face[4:14].reshape(5, 2).astype(np.float32)
            results.append(
                FaceDetection(
                    bbox=np.array([x, y, x + fw, y + fh], dtype=np.float32),
                    score=float(face[-1]),
                    kps=kps,
                )
            )
        return results


def build_detector(cfg: PerceptionConfig, project_root: Path) -> Detector:
    """Resolve the detector backend.

    ``perception.detector`` can pin ``scrfd`` (InsightFace models are
    non-commercial research only) or ``yunet`` (OpenCV Zoo, permissive), which is
    what a commercial deployment should use.
    """
    choice = (getattr(cfg, "detector", "auto") or "auto").lower()
    scrfd_path = project_root / cfg.detector_onnx
    yunet_path = project_root / cfg.yunet_onnx

    if choice == "yunet":
        if not yunet_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {yunet_path}; run scripts/download_models.py"
            )
        log.info("using YuNet detector (permissive licence): %s", yunet_path)
        return YuNetDetector(yunet_path, det_thresh=cfg.face_conf_threshold)

    if scrfd_path.exists():
        log.info("using SCRFD detector: %s", scrfd_path)
        return SCRFDDetector(scrfd_path, det_thresh=cfg.face_conf_threshold)
    if choice == "scrfd":
        raise FileNotFoundError(
            f"SCRFD model not found: {scrfd_path}; run scripts/download_models.py"
        )
    if yunet_path.exists():
        log.warning("SCRFD missing, falling back to YuNet: %s", yunet_path)
        return YuNetDetector(yunet_path, det_thresh=cfg.face_conf_threshold)
    raise FileNotFoundError(
        "no face detector available; run `python scripts/download_models.py`"
    )