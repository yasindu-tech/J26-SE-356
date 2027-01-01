"""Build the MRI strength tables from a strict training run (contract v1).

MRI has three sub-models, picked by which scans a person has: "paired" (T1 + DTI), "t1" and
"dti". Each gets its own table, built from that set's held-out predictions:

    predictions_<set>.csv  ->  models/mri/artifacts/strength_tables/strength_table_<set>.json

Each person's score is their mean held-out probability over the repeats of subject-wise
cross-validation (written by train_mri.py). The app scores a new person with the final model
from the same pipeline, as sigmoid(log-odds), which is the same 0-1 scale.

Privacy: the predictions files are person-level PPMI data. This script reads them locally and
writes and prints counts only: no subject IDs, no per-person scores.

    python models/mri/src/build_mri_strength_tables.py --run data/processed/results/20261230_002742
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import strength_table as st
from versioning import code_state, describe_file

REPO = Path(__file__).resolve().parents[3]
SETS = {
    "paired": "lgbm_t1dti",
    "t1": "lgbm_t1",
    "dti": "lgbm_dti",
}  # train_mri.MAIN_MODEL
OUT = REPO / "models" / "mri" / "artifacts" / "strength_tables"


def load_run(run: Path) -> dict:
    results = run / "results.json"
    if not results.exists():
        raise st.StrengthTableError(f"{run} has no results.json; is it a training run folder?")
    payload = json.loads(results.read_text())
    settings = payload.get("settings", {})
    mode = settings.get("harmonisation", "strict")
    if mode != "strict" or "_leak_" in run.name:
        raise st.StrengthTableError(
            f"run {run.name} used harmonisation '{mode}'. Only strict runs may build a table "
            "(CLAUDE.md 3.2)."
        )
    return payload


def build_set(run: Path, payload: dict, name: str) -> dict:
    model = SETS[name]
    report = next((s for s in payload["sets"] if s["name"] == name), None)
    if report is None:
        raise st.StrengthTableError(f"run {run.name} has no '{name}' set")
    if not report.get("valid", False):
        raise st.StrengthTableError(
            f"set '{name}' in run {run.name} failed its controls; its scores must not be used"
        )
    path = run / f"predictions_{name}.csv"
    df = pd.read_csv(path)
    if model not in df.columns or "y" not in df.columns:
        raise st.StrengthTableError(f"{path.name} has no '{model}' or 'y' column")
    if df["subject"].duplicated().any():
        raise st.StrengthTableError(f"{path.name} has more than one row for some people")
    table = st.build(df[model].to_numpy(float), df["y"].to_numpy())
    if table.n_pd != report["n_pd"] or table.n_pd + table.n_hc != report["n"]:
        raise st.StrengthTableError(
            f"set '{name}': counts in {path.name} ({table.n_pd} PD of {table.n_pd + table.n_hc}) "
            f"do not match results.json ({report['n_pd']} PD of {report['n']})"
        )
    settings = payload["settings"]
    fs = settings.get("feature_sets", {})
    fs_tag = "+".join(sorted(set(fs.values()))) if fs else "unknown"
    return {
        "contract_version": st.CONTRACT_VERSION,
        "module": "mri",
        "sub_model": name,
        "model_version": f"mri-{fs_tag}-{name}-{run.name}",
        "score_definition": (
            f"sigmoid of the {model} LightGBM log-odds (T1/DTI features, fold-internal ComBat); "
            "the table uses each person's mean held-out probability over the CV repeats"
        ),
        "built_on": {
            "dataset": "PPMI cohort_v2",
            "n_pd": table.n_pd,
            "n_hc": table.n_hc,
            "cv": (
                f"subject-wise, {settings.get('folds')} folds x {settings.get('repeats')} repeats, "
                "out-of-fold mean per person"
            ),
            "training_run": run.name,
            "feature_sets": fs,
            "run_code_dirty": settings.get("code_dirty"),
        },
        **table.to_dict(),
        "interval_method": "95% range, log method for a likelihood ratio (Simel et al. 1991)",
        "shuffle_seed": st.SEED,
        "shuffles": st.SHUFFLES,
        "inputs": {
            "predictions": describe_file(path),
            "results": describe_file(run / "results.json"),
        },
        "code": code_state(),
        "created": time.strftime("%Y-%m-%d"),
    }


def markdown(tables: dict[str, dict]) -> str:
    lines = ["# MRI strength tables", ""]
    for name, t in tables.items():
        b0 = t["built_on"]
        lines += [
            f"## {name} ({SETS[name]})",
            "",
            f"`{t['model_version']}` · {b0['n_pd']} PD, {b0['n_hc']} healthy · {b0['cv']}",
            "",
            "| Score band | PD | Healthy | Strength | 95% range |",
            "|---|---|---|---|---|",
        ]
        for b in t["bands"]:
            lines.append(
                f"| {b['low']:.4g}-{b['high']:.4g} | {b['n_pd']} | {b['n_hc']} | "
                f"x{b['strength']:.2f} | {b['ci_low']:.2f} to {b['ci_high']:.2f} |"
            )
        shuffled = ", ".join(f"x{x:.2f}" for x in t["shuffled_label_strengths"])
        lines += [
            "",
            f"Bands: {t['band_rule']}.",
            (
                f"Shuffled-label strengths, mean of {st.SHUFFLES} shuffles (should be near 1): "
                f"{shuffled} -> {t['shuffle_check']}"
            ),
        ]
        if t["merge_notes"]:
            lines += ["", "Merges: " + "; ".join(t["merge_notes"])]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True, help="training run folder")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    try:
        payload = load_run(args.run)
        tables = {s: build_set(args.run, payload, s) for s in args.sets}
    except st.StrengthTableError as e:
        print(f"Not built: {e}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        (args.out / f"strength_table_{name}.json").write_text(json.dumps(t, indent=2) + "\n")
    md = markdown(tables)
    (args.out / "strength_tables.md").write_text(md)
    print(md)
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
