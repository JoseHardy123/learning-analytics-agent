#!/usr/bin/env python
"""Download the vision/embedding models the pipeline needs.

Usage:
    python scripts/download_models.py --all      # YuNet + MediaPipe + HSEmotion + BGE + Qwen
    python scripts/download_models.py --embedding  # also prefetch bge-small-zh
    python scripts/download_models.py --buffalo  # optional additional models
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS = PROJECT_ROOT / "models"

URLS = {
    "mediapipe": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task",
    "yunet": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "expression": "https://raw.githubusercontent.com/HSE-asavchenko/face-emotion-recognition/main/"
    "models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx",
    "buffalo": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
}

CHECKSUMS = {
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "enet_b0_8_best_afew.onnx": "7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "det_10g.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "w600k_r50.onnx": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
}


def verify(path: Path, filename: str):
    if filename in CHECKSUMS and hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[filename]:
        raise ValueError(f"SHA-256 校验失败 {filename}，请确认来源并用 --force 重试")


BUFFALO_FILES = {
    "det_10g.onnx": MODELS / "scrfd" / "det_10g.onnx",
    "w600k_r50.onnx": MODELS / "arcface" / "w600k_r50.onnx",
}


def _progress(count: int, block: int, total: int) -> None:
    if total <= 0:
        return
    done = min(count * block, total)
    pct = done * 100 // total
    sys.stdout.write(f"\r  {pct:3d}%  {done / 1e6:6.1f}/{total / 1e6:.1f} MB")
    sys.stdout.flush()


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def download(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        verify(dest, dest.name)
        print(f"[skip] {_rel(dest)} already exists")
        return dest
    print(f"[get ] {url}\n    -> {_rel(dest)}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as stream:
        total = int(response.headers.get("Content-Length", 0))
        while block := response.read(1024 * 256):
            stream.write(block)
            _progress(1, stream.tell(), total)
    print()
    verify(tmp, dest.name)
    tmp.replace(dest)
    return dest


def fetch_buffalo(force: bool = False) -> None:
    needed = [p for p in BUFFALO_FILES.values() if force or not p.exists()]
    if not needed:
        print("[skip] SCRFD/ArcFace already present")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        archive = Path(tmpdir) / "buffalo_l.zip"
        download(URLS["buffalo"], archive, force=True)
        with zipfile.ZipFile(archive) as zf:
            names = {Path(n).name: n for n in zf.namelist()}
            for filename, dest in BUFFALO_FILES.items():
                if filename not in names:
                    raise ValueError(f"{filename} not found in buffalo_l.zip")
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                with zf.open(names[filename]) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out)
                verify(tmp, filename)
                tmp.replace(dest)
                print(f"[ok  ] {_rel(dest)}")


def fetch_embedding() -> None:
    print("[get ] BAAI/bge-small-zh-v1.5 (sentence-transformers)")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    dim = (getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension)()
    print(f"[ok  ] embedding model cached (dim={dim})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="默认视觉 + BGE + Qwen3-1.7B")
    parser.add_argument("--qwen", choices=["1.7B", "8B"], help="下载对应的 Qwen3")
    parser.add_argument("--buffalo", action="store_true", help="额外下载 SCRFD 和 ArcFace 权重")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-buffalo", action="store_true", help="skip the 280MB InsightFace zip")
    parser.add_argument("--embedding", action="store_true", help="prefetch the RAG embedding model")
    args = parser.parse_args()

    download(URLS["mediapipe"], MODELS / "mediapipe" / "face_landmarker.task", args.force)
    download(URLS["yunet"], MODELS / "yunet" / "face_detection_yunet_2023mar.onnx", args.force)
    download(URLS["expression"], MODELS / "expression" / "enet_b0_8_best_afew.onnx", args.force)
    if args.buffalo and not args.skip_buffalo:
        fetch_buffalo(args.force)
    if args.embedding or args.all:
        fetch_embedding()
    if args.qwen or args.all:
        from huggingface_hub import snapshot_download
        name = f"Qwen3-{args.qwen or '1.7B'}"
        snapshot_download(repo_id=f"Qwen/{name}", local_dir=MODELS / "Qwen" / name,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE*"],
                          force_download=args.force)
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
