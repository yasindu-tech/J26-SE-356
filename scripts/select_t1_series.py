"""Pick each person's T1 series (same day as their DTI) and write the T1 work lists.

This is part of the cohort definition, not just a to-do list: it decides WHICH T1 each
person's features come from (scripts/make_mri_labels.py relies on it). The lists it writes
keep their original names (data/interim/t1_todo_part<N>.csv), which run_t1.sh, sync.sh and
merge_t1_results.py read.

Who: every person with a finished DTI v2 result (data/processed/dti_v2/<s>/<s>_FA_mni.nii.gz)
whose T1 is not finished yet (data/processed/t1/<s>/ lacks preprocess_t1's final files).

Which T1: from every conversion table (data/interim/*conversion*.csv), the "ok" T1 series of
that person, preferring one from the SAME day as their converted DTI (the date part of
visit_date), so both scans
show the brain at the same time. Only T1 files that are on this Mac are used.

The parts never share a person, so N copies of preprocess_t1.py can run side by side, each
with its own --results file:

    python scripts/select_t1_series.py --parts 3
    python models/mri/src/preprocess_t1.py --table data/interim/t1_todo_part1.csv \\
        --results data/interim/t1_todo_part1_results.csv

Prints counts only. Nothing here is committed: data/ is git-ignored (CLAUDE.md section 4).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
DTI_V2 = ROOT / "data" / "processed" / "dti_v2"
T1_OUT = ROOT / "data" / "processed" / "t1"
T1_FINAL = ("_n4_brain_mask.nii.gz", "_mni.nii.gz", "_fast_seg.nii.gz")  # preprocess_t1.py


def conversion_rows() -> pd.DataFrame:
    frames = []
    for table in sorted(INTERIM.glob("*conversion*.csv")):
        df = pd.read_csv(table, dtype=str)
        if {"subject_id", "kind", "status", "nifti_path"} <= set(df.columns):
            frames.append(df[df["status"] == "ok"])
    rows = pd.concat(frames, ignore_index=True)
    if "visit_date" not in rows.columns:
        rows["visit_date"] = ""
    return rows.fillna("")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--parts", type=int, default=3)
    ap.add_argument("--out-prefix", default="t1_todo")
    args = ap.parse_args()

    rows = conversion_rows()
    dti_done = {p.name for p in DTI_V2.iterdir() if (p / f"{p.name}_FA_mni.nii.gz").exists()}
    t1_done = (
        {
            p.name
            for p in T1_OUT.iterdir()
            if p.is_dir() and all((p / f"{p.name}{s}").exists() for s in T1_FINAL)
        }
        if T1_OUT.is_dir()
        else set()
    )
    wanted = dti_done - t1_done

    t1 = rows[rows["kind"] == "t1"].drop_duplicates(["subject_id", "nifti_path"])
    t1 = t1[t1["subject_id"].isin(wanted)]
    on_disk = t1["nifti_path"].map(lambda p: (ROOT / p).exists())
    # visit_date carries the acquisition time too ("2021-03-04_10_15_22.0"), and the T1 and DTI
    # of one session are taken minutes apart, so compare the day only
    rows = rows.assign(day=rows["visit_date"].str.slice(0, 10))
    t1 = t1.assign(day=t1["visit_date"].str.slice(0, 10))
    dti_days = rows[rows["kind"].str.startswith("dti")].groupby("subject_id")["day"].agg(set)
    same_visit = [
        bool(r.day) and r.day in dti_days.get(r.subject_id, set()) for r in t1.itertuples()
    ]
    t1 = t1.assign(on_disk=on_disk.to_numpy(), same_visit=same_visit)
    usable = t1[t1["on_disk"]].sort_values(["subject_id", "same_visit"], ascending=[True, False])
    chosen = usable.drop_duplicates("subject_id")

    print(f"DTI v2 done: {len(dti_done)} people; T1 already done: {len(dti_done & t1_done)}")
    print(f"T1 still to do: {len(wanted)} people")
    print(
        f"  with a T1 on this Mac: {len(chosen)} "
        f"(same visit as their DTI: {int(chosen['same_visit'].sum())}, "
        f"other visit: {int((~chosen['same_visit']).sum())})"
    )
    converted_not_here = set(t1["subject_id"]) - set(chosen["subject_id"])
    print(f"  T1 converted but file not on this Mac (run sync.sh pull): {len(converted_not_here)}")
    print(f"  no converted T1 at all (needs downloading): {len(wanted - set(t1['subject_id']))}")

    chosen = chosen.reset_index(drop=True)
    for i in range(args.parts):
        part = chosen.iloc[i :: args.parts]
        out = INTERIM / f"{args.out_prefix}_part{i + 1}.csv"
        part[["subject_id", "image_id", "visit_date", "status", "kind", "nifti_path"]].to_csv(
            out, index=False
        )
        print(f"  wrote {out.relative_to(ROOT)}: {len(part)} people")


if __name__ == "__main__":
    main()
