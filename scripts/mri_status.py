"""Where the PPMI MRI data stands: DTI (recipe v2) and T1, by group. Counts only.

This is the script behind the cohort's exclusion counts in docs/mri/versions.md (no usable DTI
series, rejected by the quality check), so keep it: CLAUDE.md 3.6 needs every quoted count to
come from a script.

Reads, on the Mac (after `sync.sh pull`):
  data/raw/ida/idaSearch_*.csv            group (PD / Control) of each subject
  data/interim/*conversion*.csv           who has a converted DTI / T1 (status "ok")
  data/processed/dti_v2/<subject>/        a finished v2 result (<subject>_FA_mni.nii.gz)
  data/interim/cloud/*_results.csv        why an unfinished person failed
  data/interim/cloud/*_table.csv          who is in a cloud batch (queued or running)
  data/processed/t1/<subject>/            a finished T1 result (preprocess_t1 FINAL_SUFFIXES)

The cohort is every PPMI subject with a converted DTI. Nothing is printed per person, and
nothing here is committed: data/ is git-ignored (CLAUDE.md section 4).

    python scripts/mri_status.py
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
CLOUD = INTERIM / "cloud"
DTI_V2 = ROOT / "data" / "processed" / "dti_v2"
T1_OUT = ROOT / "data" / "processed" / "t1"
T1_FINAL = ("_n4_brain_mask.nii.gz", "_mni.nii.gz", "_fast_seg.nii.gz")  # preprocess_t1.py
MISSING_DATA = re.compile(r"no DTI series|not found|no such file", re.I)


def groups() -> dict[str, str]:
    search = sorted((ROOT / "data/raw/ida").glob("idaSearch_*.csv"))[-1]
    frame = pd.read_csv(search, usecols=["Subject ID", "Research Group"], dtype=str)
    return dict(zip(frame["Subject ID"], frame["Research Group"], strict=True))


def converted() -> tuple[set[str], set[str]]:
    dti: set[str] = set()
    t1: set[str] = set()
    for table in INTERIM.glob("*conversion*.csv"):
        frame = pd.read_csv(table, dtype=str)
        if not {"subject_id", "kind", "status"} <= set(frame.columns):
            continue
        ok = frame[frame["status"] == "ok"]
        dti.update(ok.loc[ok["kind"].str.startswith("dti", na=False), "subject_id"])
        t1.update(ok.loc[ok["kind"] == "t1", "subject_id"])
    return dti, t1


def dti_state(subjects: set[str]) -> dict[str, str]:
    failures: dict[str, str] = {}
    missing_count: dict[str, int] = {}
    for f in sorted(CLOUD.glob("*_results.csv"), key=lambda p: p.stat().st_mtime):
        res = pd.read_csv(f, dtype=str)
        for row in res.itertuples():
            reason = "" if row.status == "ok" else str(row.reason or "")
            failures[row.subject_id] = reason
            if reason and MISSING_DATA.search(reason):
                missing_count[row.subject_id] = missing_count.get(row.subject_id, 0) + 1
    in_batch: set[str] = set()
    for f in CLOUD.glob("*_table.csv"):
        in_batch.update(pd.read_csv(f, dtype=str, usecols=["subject_id"])["subject_id"])
    state = {}
    for s in subjects:
        if (DTI_V2 / s / f"{s}_FA_mni.nii.gz").exists():
            state[s] = "done"
        elif s in failures and failures[s] and not MISSING_DATA.search(failures[s]):
            state[s] = "rejected (quality check)"
        elif s in failures and failures[s] and missing_count.get(s, 0) >= 2:
            state[s] = "no usable DTI in IDA (excluded)"
        elif s in failures and failures[s]:
            state[s] = "missing data (to re-download)"
        elif s in in_batch:
            state[s] = "in a cloud batch (running / queued)"
        else:
            state[s] = "not processed yet"
    return state


def t1_state(subjects: set[str], t1_converted: set[str]) -> dict[str, str]:
    state = {}
    for s in subjects:
        if all((T1_OUT / s / f"{s}{sfx}").exists() for sfx in T1_FINAL):
            state[s] = "done"
        elif s in t1_converted:
            state[s] = "converted, not processed yet"
        else:
            state[s] = "not downloaded yet"
    return state


def main() -> None:
    group = groups()
    dti, t1 = converted()
    cohort = {s for s in dti if s in group}  # PPMI subjects only
    frame = pd.DataFrame(
        {
            "group": [group[s] for s in sorted(cohort)],
            "dti": pd.Series(dti_state(cohort))[sorted(cohort)].to_numpy(),
            "t1": pd.Series(t1_state(cohort, t1))[sorted(cohort)].to_numpy(),
        }
    )
    pd.set_option("display.width", 140)
    for col, title in (("dti", "DTI (recipe v2)"), ("t1", "T1")):
        table = pd.crosstab(frame[col], frame["group"], margins=True, margins_name="Total")
        print(f"\n{title}: people\n{table.to_string()}")
    both = frame[(frame.dti == "done") & (frame.t1 == "done")]
    print(f"\nready for the model (DTI v2 done AND T1 done): {len(both)} people "
          f"{both.group.value_counts().to_dict()}")
    print(f"\ncohort: {len(frame)} PPMI people with a converted DTI "
          f"{frame.group.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
