"""Run the combining rule for one patient: JSON in on stdin, JSON out on stdout.

The backend runs this as a separate process (like predict_scan.py for MRI), so the backend
itself needs no numpy. Input:

    {
      "tests": [{"module": "mri", "usable": true, "score": 0.83,
                 "model_version": "mri-fs3-paired-20261230_002742", "sub_model": "paired"},
                {"module": "voice", "usable": false, "reason": "recording too short"}],
      "starting_chance": 0.02,
      "lines": null,                      # or [low, high]; null until the team sets them
      "table_paths": ["models/mri/artifacts/strength_tables/strength_table_paired.json", ...]
    }

Output: {"result": {...evidence_rule.Result...}, "chance_at_prevalence": {"0.01": ..., ...},
"tables": [...], "ignored_tables": [...]}. On a broken rule: {"error": "..."} and exit code 2.

``chance_at_prevalence`` answers "how often is a result like this right?" at clinics where 1, 2
or 5 in 100 have Parkinson's: the same strengths multiplied onto each starting chance. It is
exact (no estimation), and it is what the screen shows next to the decision.

A file that is not a band table (for example the walking-item table, which has levels, not
bands) is listed in ``ignored_tables`` with the reason, never silently used.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import evidence_rule as er

PREVALENCES = (0.01, 0.02, 0.05)


def load_band_tables(paths: list[str]) -> tuple[dict, list[dict]]:
    """Band tables by (module, sub_model); other files are reported, not used."""
    usable, ignored = [], []
    for p in paths:
        try:
            d = json.loads(Path(p).read_text())
        except (OSError, json.JSONDecodeError) as e:
            ignored.append(
                {"file": Path(p).name, "reason": f"could not be read ({e.__class__.__name__})"}
            )
            continue
        if "bands" not in d:
            ignored.append(
                {
                    "file": Path(p).name,
                    "reason": "not a band table (walking levels are shown beside)",
                }
            )
            continue
        usable.append(p)
    return er.load_tables(usable), ignored


def chance_at(prevalence: float, contributions: list[er.Contribution]) -> float:
    odds = prevalence / (1 - prevalence) * math.prod(c.strength for c in contributions)
    return odds / (1 + odds)


def run(request: dict) -> dict:
    tests = [
        er.ModuleResult(
            module=str(t["module"]),
            usable=bool(t.get("usable")),
            score=None if t.get("score") is None else float(t["score"]),
            reason=t.get("reason"),
            model_version=t.get("model_version"),
            sub_model=t.get("sub_model"),
        )
        for t in request.get("tests", [])
    ]
    lines = request.get("lines")
    tables, ignored = load_band_tables(list(request.get("table_paths", [])))
    result = er.combine(
        tests, tables, float(request["starting_chance"]), tuple(lines) if lines else None
    )
    return {
        "result": result.to_dict(),
        "chance_at_prevalence": (
            {f"{p:g}": chance_at(p, result.contributions) for p in PREVALENCES}
            if result.contributions
            else None
        ),
        "tables": [
            {"module": t.module, "sub_model": t.sub_model, "model_version": t.model_version}
            for t in tables.values()
        ],
        "ignored_tables": ignored,
    }


def main() -> int:
    try:
        out = run(json.loads(sys.stdin.read()))
    except (er.EvidenceRuleError, KeyError, TypeError, ValueError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
