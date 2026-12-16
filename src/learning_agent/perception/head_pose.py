"""Head pose estimation from landmarks via solvePnP."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# LearnOpenCV canonical 3D face model (millimetres, y-up).
MODEL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],  # nose tip
        [0.0, -330.0, -65.0],  # chin
        [-225.0, 170.0, -135.0],  # left eye outer corner (image left)
        [225.0, 170.0, -135.0],  # right eye outer corner (image right)
        [-150.0, -150.0, -125.0],  # left mouth corner
        [150.0, -150.0, -125.0],  # right mouth corner
    ],
    dtype=np.float64,
)

# MediaPipe landmark ids matching MODEL_POINTS order.
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


@dataclass
class HeadPose:
    pitch: float  # positive = looking down
    yaw: float  # positive = turned to the image right
    roll: float  # positive = tilted clockwise
    ok: bool = True


def _camera_matrix(width: int, height: int) -> np.ndarray:
    focal = float(width)
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def estimate_head_pose(
    landmarks: np.ndarray, image_size: tuple[int, int], pitch_sign: float = 1.0
) -> HeadPose:
    """``image_size`` is ``(width, height)`` of the full frame."""
    width, height = image_size
    image_points = landmarks[np.asarray(LANDMARK_IDS, dtype=np.int64)].astype(np.float64)
    if image_points.shape != (6, 2):
        return HeadPose(0.0, 0.0, 0.0, ok=False)

    camera = _camera_matrix(width, height)
    dist = np.zeros((4, 1))
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return HeadPose(0.0, 0.0, 0.0, ok=False)

    rmat, _ = cv2.Rodrigues(rvec)
    projection = np.hstack((rmat, tvec.reshape(3, 1)))
    angles = cv2.decomposeProjectionMatrix(projection)[6].ravel()
    pitch, yaw, roll = (float(a) for a in angles[:3])

    # decomposeProjectionMatrix can return angles outside a natural head range.
    def _clamp(v: float) -> float:
        if v > 90.0:
            v = 180.0 - v
        elif v < -90.0:
            v = -180.0 - v
        return max(-90.0, min(90.0, v))

    return HeadPose(
        pitch=_clamp(pitch) * pitch_sign,
        yaw=_clamp(yaw),
        roll=_clamp(roll),
        ok=True,
    )