"""Versioning for the MRI data products: what produced a file, from which inputs.

Every cohort, feature table and training result gets a ``*.manifest.json`` next to it:

    {"kind": "t1_features", "version": "fs2", "created": "...",
     "code": {"commit": "abc1234", "dirty": true},
     "inputs": {"t1_table": {"path": "data/interim/t1_preprocess_table.csv",
                             "sha256": "...", "bytes": 12345}, ...},
     "settings": {...}, "counts": {...}}

The sha256 fingerprints say exactly which version of each input was used, so two results can
be compared, or a result reproduced, without guessing. Paths are repo-relative. Manifests hold
file names, settings and counts only, never subject IDs (CLAUDE.md section 4); the data files
they describe stay under data/ and are never committed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def code_state(repo: Path = REPO) -> dict[str, Any]:
    """Git commit and whether the working tree had uncommitted changes (results made from
    uncommitted code cannot be reproduced from git alone, so this is recorded)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=repo
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                cwd=repo,
            ).stdout.strip()
        )
    except OSError:
        return {"commit": "unknown", "dirty": None}
    return {"commit": commit or "unknown", "dirty": dirty if commit else None}


def _rel(path: Path, repo: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path)


def describe_file(path: Path, repo: Path = REPO) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"path": _rel(path, repo), "missing": True}
    return {"path": _rel(path, repo), "sha256": sha256(path), "bytes": path.stat().st_size}


def manifest(
    kind: str,
    version: str,
    inputs: dict[str, Path | list[Path]],
    settings: dict[str, Any] | None = None,
    counts: dict[str, Any] | None = None,
    repo: Path = REPO,
) -> dict[str, Any]:
    described: dict[str, Any] = {}
    for name, value in inputs.items():
        if isinstance(value, (list, tuple)):
            described[name] = [describe_file(p, repo) for p in value]
        else:
            described[name] = describe_file(value, repo)
    return {
        "kind": kind,
        "version": version,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code": code_state(repo),
        "inputs": described,
        "settings": settings or {},
        "counts": counts or {},
    }


def manifest_path(output: Path) -> Path:
    """x/t1_features.csv -> x/t1_features.manifest.json; a folder -> folder/manifest.json"""
    output = Path(output)
    return output / "manifest.json" if output.is_dir() else output.with_suffix(".manifest.json")


def write_manifest(output: Path, data: dict[str, Any]) -> Path:
    path = manifest_path(output)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")
    return path


def read_manifest(output: Path) -> dict[str, Any] | None:
    path = manifest_path(output)
    return json.loads(path.read_text()) if path.exists() else None
