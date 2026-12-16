#!/usr/bin/env python
"""Build a zip of the project for another machine (e.g. Windows).

    python scripts/package.py                  # code only, ~200 KB
    python scripts/package.py --with-models    # + model weights, ~4.2 GB

The archive never contains `data/` (databases, uploads, recordings) or caches.
With ``--with-models`` the `models/Qwen` symlink is resolved and the real files
are stored, so the zip extracts correctly on Windows.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "data", "models", ".venv", "dist", "build", ".ruff_cache", ".mypy_cache", ".cache", "venv", ".tox"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".DS_Store", ".log"}


def _iter_files(root: Path):
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            name for name in dirnames
            if name not in SKIP_DIRS and not name.endswith(".egg-info") and not name.startswith(".venv")
        ]
        for name in filenames:
            if name.endswith(".pyc") or name in (".DS_Store",):
                continue
            path = Path(current) / name
            relative = path.relative_to(root)
            if relative.parts[0] not in {"src", "scripts", "web", "docs", "configs", "tests", "deploy", ".github",
                                         ".gitignore", "README.md", "LICENSE", "run.sh", "run.ps1", "start.cmd",
                                         "start.command", "pyproject.toml", "requirements.txt"}:
                continue
            if relative.parts[0] == "configs" and name != "default.yaml":
                continue
            if (path.is_symlink() or name.startswith(".env") or name.endswith(".local.yaml")
                    or name == "REVIEW_PROMPT.md" or path.suffix in {".db", ".sqlite", ".zip", ".key", ".pem", ".mp4"}
                    or path.suffix in SKIP_SUFFIXES):
                continue
            yield path


def _iter_model_files():
    models = PROJECT_ROOT / "models"
    if not models.exists():
        return
    for entry in models.iterdir():
        real = entry.resolve()
        if real.is_file():
            yield entry, real
            continue
        for path in real.rglob("*"):
            if path.is_file() and path.suffix not in (".pyc",):
                yield entry / path.relative_to(real), path


def build(output: Path, with_models: bool) -> None:
    added = 0
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in _iter_files(PROJECT_ROOT):
            archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
            added += 1
        if with_models:
            for arc_path, real_path in _iter_model_files():
                archive.write(real_path, arc_path.relative_to(PROJECT_ROOT).as_posix())
                added += 1
    size = output.stat().st_size
    print(f"{output}  ({size / 1e6:.1f} MB, {added} files)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-models", action="store_true", help="包含 models/ 权重（约 4.2GB）")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    suffix = "with-models" if args.with_models else "code"
    output = Path(args.output) if args.output else (
        PROJECT_ROOT.parent / f"learning-agent-{date.today().isoformat()}-{suffix}.zip"
    )
    build(output, args.with_models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
