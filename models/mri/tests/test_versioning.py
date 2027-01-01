"""Tests for models/mri/src/versioning.py: manifests record inputs by fingerprint."""

from __future__ import annotations

import json
from pathlib import Path

from versioning import manifest, manifest_path, read_manifest, sha256, write_manifest


def test_manifest_fingerprints_inputs_and_round_trips(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    a.write_text("x\n1\n")
    out = tmp_path / "features.csv"
    out.write_text("y\n")
    m = manifest(
        "t1_features",
        "fs2",
        {"table": a, "lists": [a, tmp_path / "gone.csv"]},
        settings={"k": 1},
        counts={"people": 1},
        repo=tmp_path,
    )
    assert m["inputs"]["table"] == {"path": "a.csv", "sha256": sha256(a), "bytes": 4}
    assert m["inputs"]["lists"][1] == {"path": "gone.csv", "missing": True}
    assert m["version"] == "fs2" and set(m["code"]) == {"commit", "dirty"}
    p = write_manifest(out, m)
    assert p == tmp_path / "features.manifest.json" == manifest_path(out)
    assert read_manifest(out)["counts"] == {"people": 1}
    json.loads(p.read_text())  # valid JSON


def test_a_changed_input_gets_a_different_fingerprint(tmp_path: Path) -> None:
    a = tmp_path / "a.csv"
    a.write_text("1")
    before = sha256(a)
    a.write_text("2")
    assert sha256(a) != before


def test_folder_outputs_get_manifest_inside(tmp_path: Path) -> None:
    assert manifest_path(tmp_path) == tmp_path / "manifest.json"
