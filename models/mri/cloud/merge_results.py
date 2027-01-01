"""Add the cloud batches' results to the Mac's recipe-v2 DTI table (run on the Mac).

After `sync.sh pull`, the cloud people's output folders are in data/processed/dti_v2, but
data/interim/dti_v2/dti_preprocess_table.csv does not list them yet. This adds every row from
data/interim/cloud/*_results.csv (not check*). When a person appears more than once, an "ok" row
wins over a "failed" one, and a later batch wins over an earlier one. Rows marked "ok"
are only accepted when the person's result files really exist here.

The old table is kept as dti_preprocess_table.before_merge.csv. Prints counts only.

Usage (repo root, venv active):
    python models/mri/cloud/merge_results.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "models" / "mri" / "src"))
from preprocess_dti import final_outputs_exist  # noqa: E402

TABLE = REPO_ROOT / "data" / "interim" / "dti_v2" / "dti_preprocess_table.csv"
CLOUD = REPO_ROOT / "data" / "interim" / "cloud"
DONE = REPO_ROOT / "data" / "processed" / "dti_v2"


def main() -> int:
    # every batch's results (batch00, cloud01, a re-run's timestamped copy, ...), oldest first,
    # so a later run wins; recheck runs are named check* and are left out
    batch_files = sorted(
        (f for f in CLOUD.glob("*_results.csv") if not f.name.startswith("check")),
        key=lambda f: f.stat().st_mtime,
    )
    if not batch_files:
        print("no cloud batch results found - run sync.sh pull first")
        return 2
    parts = []
    if TABLE.exists():
        parts.append(pd.read_csv(TABLE, dtype=str).assign(_order=0))
    for i, f in enumerate(batch_files, start=1):
        parts.append(pd.read_csv(f, dtype=str).assign(_order=i))
    df = pd.concat(parts, ignore_index=True)

    claimed_ok = df["status"] == "ok"
    has_files = df["subject_id"].map(lambda s: final_outputs_exist(DONE / s, s))
    bad = claimed_ok & ~has_files & (df["_order"] > 0)
    df.loc[bad, "status"] = "failed"
    df.loc[bad, "reason"] = "cloud said ok but result files are missing on the Mac (pull again)"

    df["_ok"] = (df["status"] == "ok").astype(int)
    merged = (
        df.sort_values(["subject_id", "_ok", "_order"])
        .groupby("subject_id", as_index=False)
        .tail(1)
        .drop(columns=["_ok", "_order"])
        .sort_values("subject_id")
    )

    before = 0
    if TABLE.exists():
        before = len(pd.read_csv(TABLE, dtype=str))
        shutil.copy2(TABLE, TABLE.with_name("dti_preprocess_table.before_merge.csv"))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(TABLE, index=False)
    ok = int((merged["status"] == "ok").sum())
    print(f"cloud batch files: {len(batch_files)}")
    print(f"people in table: {before} before -> {len(merged)} after")
    print(f"ok: {ok}   failed: {len(merged) - ok}")
    if bad.any():
        print(f"WARNING: {int(bad.sum())} cloud rows said ok but files were missing")
    print(f"wrote {TABLE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
