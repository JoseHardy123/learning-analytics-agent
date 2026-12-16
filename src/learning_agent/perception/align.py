"""Face alignment (5-point similarity transform) and crop helpers."""

from __future__ import annotations

import cv2
import numpy as np

# ArcFace reference template for a 112x112 aligned face.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def norm_crop(image: np.ndarray, kps: np.ndarray, out_size: int = 112) -> np.ndarray:
    """Align a face to ``out_size`` using 5 landmarks (left-eye, right-eye, nose,
    left-mouth, right-mouth order as produced by SCRFD)."""
    template = ARCFACE_TEMPLATE_112 * (out_size / 112.0)
    kps = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(kps, template, method=cv2.LMEDS)
    if matrix is None:
        h, w = image.shape[:2]
        matrix = cv2.getAffineTransform(
            np.float32([[0, 0], [w, 0], [0, h]]),
            np.float32([[0, 0], [out_size, 0], [0, out_size]]),
        )
    return cv2.warpAffine(
        image, matrix, (out_size, out_size), borderValue=0.0, flags=cv2.INTER_LINEAR
    )


def crop_square(
    image: np.ndarray, bbox: np.ndarray, margin: float = 0.25
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Square crop around ``bbox`` (x1,y1,x2,y2) with margin, clamped to image.

    Returns the crop and the ``(x, y, w, h)`` offset needed to map landmarks back.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2 * margin)
    half = side / 2.0
    left = int(round(cx - half))
    top = int(round(cy - half))
    size = int(round(side))
    left = max(0, min(left, max(0, w - 1)))
    top = max(0, min(top, max(0, h - 1)))
    size = max(2, min(size, min(w - left, h - top)))
    crop = image[top : top + size, left : left + size].copy()
    return crop, (left, top, size, size)