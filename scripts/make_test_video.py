#!/usr/bin/env python
"""Build a small face video for smoke tests (cross-platform, needs ffmpeg).

    python scripts/make_test_video.py            # -> data/test_face.mp4
    python scripts/make_test_video.py out.mp4
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
FILTER = (
    "scale=1280:720:force_original_aspect_ratio=decrease,"
    "pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=0x101010"
)


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found. Install it first:")
        print("  macOS:   brew install ffmpeg")
        print("  Windows: winget install Gyan.FFmpeg   (or scoop install ffmpeg)")
        print("  Linux:   sudo apt install ffmpeg")
        return 1

    output = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "data" / "test_face.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        portrait = Path(tmp) / "portrait.jpg"
        print("downloading sample portrait...")
        urllib.request.urlretrieve(PORTRAIT_URL, portrait)
        print(f"building 150s 1280x720 video -> {output}")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-loop", "1", "-i", str(portrait),
                "-t", "150", "-r", "10",
                "-vf", FILTER,
                "-pix_fmt", "yuv420p", str(output),
            ],
            check=True,
        )
    print("done:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())