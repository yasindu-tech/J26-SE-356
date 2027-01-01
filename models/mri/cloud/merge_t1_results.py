"""Add the cloud T1 results to the Mac's T1 table (run on the Mac, after sync.sh t1pull).

t1_features.py reads data/interim/t1_preprocess_table.csv to know who has a finished T1.
The cloud work lists wrote their own tables (data/interim/t1_todo_part*_results.csv); this
adds every row to the main table. When a person appears more than once, an "ok" row wins over
a "failed" one, and a later table wins over an earlier one. An "ok" row is only accepted when
the person's T1 result files really exist here.

The old table is kept as t1_preprocess_table.before_merge.csv. Prints counts only.

    python models/mri/cloud/merge_t1_results.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
INTERIM = REPO / "data" / "interim"
TABLE = INTERIM / "t1_preprocess_table.csv"
T1_OUT = REPO / "data" / "processed" / "t1"
T1_FINAL = ("_n4_brain_mask.nii.gz", "_mni.nii.gz", "_fast_seg.nii.gz")  # preprocess_t1.py


def outputs_exist(subject: str) -> bool:
    return all((T1_OUT / subject / f"{subject}{s}").exists() for s in T1_FINAL)


def main() -> int:
    parts = sorted(INTERIM.glob("t1_todo_part*_results.csv"), key=lambda p: p.stat().st_mtime)
    if not parts:
        print("no cloud T1 results found - run sync.sh t1pull first")
        return 2
    frames = []
    if TABLE.exists():
        frames.append(pd.read_csv(TABLE, dtype=str).assign(_order=0))
    for i, f in enumerate(parts, start=1):
        frames.append(pd.read_csv(f, dtype=str).assign(_order=i))
    df = pd.concat(frames, ignore_index=True)
    before = df.loc[df["_order"] == 0, "subject_id"].nunique() if TABLE.exists() else 0

    claimed_ok = df["status"] == "ok"
    real = df["subject_id"].map(outputs_exist)
    missing = int((claimed_ok & ~real).sum())
    df.loc[claimed_ok & ~real, ["status", "reason"]] = ["failed", "result files not on this Mac"]

    df["_ok"] = (df["status"] == "ok").astype(int)
    df = df.sort_values(["subject_id", "_ok", "_order"]).drop_duplicates("subject_id", keep="last")
    df = df.drop(columns=["_ok", "_order"])

    if TABLE.exists():
        shutil.copy2(TABLE, TABLE.with_name("t1_preprocess_table.before_merge.csv"))
    df.to_csv(TABLE, index=False)
    ok = int((df["status"] == "ok").sum())
    print(f"cloud T1 tables: {len(parts)}")
    print(f"people in table: {before} before -> {len(df)} after")
    print(f"ok: {ok}   failed: {len(df) - ok}")
    if missing:
        print(f"note: {missing} rows said ok but their files are not here (run sync.sh t1pull)")
    print(f"wrote {TABLE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
