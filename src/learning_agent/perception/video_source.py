"""Video input abstraction: file / webcam / RTSP behave identically downstream."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    timestamp: float  # seconds since stream start
    wall_time: datetime
    image: np.ndarray


class VideoSource:
    """Thin wrapper around ``cv2.VideoCapture``.

    ``source`` accepts a file path, ``"0"`` / ``0`` for the default camera, or an
    ``rtsp://`` URL. Frame timestamps are mapped onto wall-clock time so the
    memory layer can answer "what happened at 15:20".
    """

    def __init__(
        self,
        source: str | int,
        start_wall_time: datetime | None = None,
        reconnect_attempts: int = 3,
    ):
        self.source = source
        self.start_wall_time = start_wall_time
        self.reconnect_attempts = reconnect_attempts
        self.cap: cv2.VideoCapture | None = None
        self.fps: float = 25.0
        self.width: int = 0
        self.height: int = 0
        self.total_frames: int | None = None
        self._is_stream = False
        self._base_wall: datetime | None = None

    # ------------------------------------------------------------------ open
    def open(self) -> "VideoSource":
        target: str | int
        if isinstance(self.source, int) or (
            isinstance(self.source, str) and self.source.isdigit()
        ):
            target = int(self.source)
            self._is_stream = True
        else:
            target = str(self.source)
            self._is_stream = target.startswith(("rtsp://", "rtmp://", "http://"))
            if not self._is_stream and not Path(target).exists():
                raise FileNotFoundError(f"video file not found: {target}")

        # DirectShow opens faster than the default MSMF backend on Windows.
        backend = cv2.CAP_DSHOW if (sys.platform == "win32" and isinstance(target, int)) else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(target, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source: {target}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.total_frames = total if total > 0 else None

        now = datetime.now()
        if self.start_wall_time is not None:
            self._base_wall = self.start_wall_time
        elif self._is_stream:
            self._base_wall = now
        elif self.total_frames:
            self._base_wall = now - timedelta(seconds=self.total_frames / self.fps)
        else:
            self._base_wall = now
        return self

    # ---------------------------------------------------------------- frames
    def iter_frames(self, stride: int = 1, skip_seconds: float = 0.0) -> Iterator[Frame]:
        if self.cap is None:
            self.open()
        assert self.cap is not None
        assert self._base_wall is not None

        if skip_seconds > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, skip_seconds * 1000.0)
            idx = int(skip_seconds * self.fps)
        else:
            idx = 0

        started = time.monotonic()
        while True:
            ok, image = self.cap.read()
            if not ok:
                if self._is_stream and self._try_reconnect():
                    continue
                break
            if idx % stride == 0:
                if self._is_stream:
                    ts = time.monotonic() - started + skip_seconds
                else:
                    ts = idx / self.fps
                yield Frame(
                    index=idx,
                    timestamp=ts,
                    wall_time=self._base_wall + timedelta(seconds=ts),
                    image=image,
                )
            idx += 1
        self.release()

    def _try_reconnect(self) -> bool:
        if self.reconnect_attempts <= 0:
            return False
        self.reconnect_attempts -= 1
        for attempt in range(3):
            time.sleep(1.0)
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.source)
            if self.cap.isOpened():
                return True
        return False

    @property
    def duration_seconds(self) -> float | None:
        if self.total_frames and self.fps:
            return self.total_frames / self.fps
        return None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.release()


def probe(path: str | Path) -> dict:
    """Lightweight metadata probe used by the CLI and tests."""
    cap = cv2.VideoCapture(str(path))
    try:
        return {
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "opened": cap.isOpened(),
        }
    finally:
        cap.release()
