"""Tests for combine_cli.py, the process the backend runs. Made-up tables only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import combine_cli as cli
import pytest
from test_evidence_rule import MRI, VOICE

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "combine_cli.py"


def _paths(tmp_path: Path, *tables: dict) -> list[str]:
    out = []
    for i, t in enumerate(tables):
        p = tmp_path / f"strength_table_{i}.json"
        p.write_text(json.dumps(t))
        out.append(str(p))
    return out


def _request(tmp_path: Path, **over) -> dict:
    req = {
        "tests": [
            {
                "module": "mri",
                "usable": True,
                "score": 0.9,
                "model_version": "mri-v2",
                "sub_model": "paired",
            },
            {"module": "voice", "usable": False, "reason": "recording too short"},
        ],
        "starting_chance": 0.02,
        "lines": None,
        "table_paths": _paths(tmp_path, MRI, VOICE),
    }
    return req | over


def test_result_and_chance_at_each_prevalence(tmp_path: Path) -> None:
    out = cli.run(_request(tmp_path))
    r = out["result"]
    assert r["decision"] is None and r["decision_text"] == "Referral lines not set yet"
    assert [c["module"] for c in r["contributions"]] == ["mri"]
    assert {s["module"]: s["reason"] for s in r["skipped"]}["voice"] == "recording too short"
    at = out["chance_at_prevalence"]
    assert at["0.02"] == pytest.approx(r["final_chance"])
    assert at["0.01"] < at["0.02"] < at["0.05"]
    odds = 0.05 / 0.95 * 2.38
    assert at["0.05"] == pytest.approx(odds / (1 + odds))


def test_walking_level_table_is_reported_not_used(tmp_path: Path) -> None:
    gait = {"contract_version": "1.3", "module": "gait", "levels": [{"level": "0"}]}
    req = _request(tmp_path)
    (tmp_path / "g").mkdir()
    req["table_paths"] += _paths(tmp_path / "g", gait)
    out = cli.run(req)
    assert out["ignored_tables"] and "not a band table" in out["ignored_tables"][0]["reason"]
    assert {t["module"] for t in out["tables"]} == {"mri", "voice"}


def test_lines_give_a_decision(tmp_path: Path) -> None:
    out = cli.run(_request(tmp_path, lines=[0.01, 0.04]))
    assert out["result"]["decision"] == "refer"  # 2% x 2.38 is about 4.6%, above the high line


def test_no_usable_test_gives_no_chance(tmp_path: Path) -> None:
    out = cli.run(_request(tmp_path, tests=[{"module": "voice", "usable": False, "reason": "x"}]))
    assert out["result"]["final_chance"] is None and out["chance_at_prevalence"] is None


def test_process_reports_a_broken_rule_as_an_error(tmp_path: Path) -> None:
    req = _request(tmp_path)
    req["tests"][0]["model_version"] = "some-other-model"
    p = subprocess.run(
        [sys.executable, str(SCRIPT)], input=json.dumps(req), capture_output=True, text=True
    )
    assert p.returncode == 2 and "rebuild the table" in json.loads(p.stdout)["error"]


def test_process_answers_with_json(tmp_path: Path) -> None:
    p = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps(_request(tmp_path)),
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0 and json.loads(p.stdout)["result"]["final_chance"] > 0.02
