"""Label file for the MRI model: one row per person with group, sex and age, for recipe v2.

Who: everyone with an "ok" DTI v2 result (data/interim/dti_v2/dti_preprocess_table.csv).
What: Research Group, Sex and Age come from the IDA search export
(data/raw/ida/idaSearch_*.csv), taken from the row of the DTI series that was actually used
(its Image ID), so the age is the age at that scan's visit. The T1 of that person is from
the same day (scripts/select_t1_series.py).

The columns match what models/mri/src/training_data.py reads ("Subject ID", "Research
Group", "Sex", "Age", plus "Visit" and "Study Date"). Only PD and Control are written;
anyone else, or anyone the search file cannot place, is counted and left out, never guessed.

    python scripts/make_mri_labels.py      # writes data/interim/mri_labels_v2.csv

Prints counts only. Nothing here is committed: data/ is git-ignored (CLAUDE.md section 4).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models" / "mri" / "src"))
from versioning import manifest, write_manifest  # noqa: E402

COHORT_VERSION = "cohort_v2"  # PD + Control with a DTI v2 result; same-day T1 (see docs)
RESULTS = ROOT / "data" / "interim" / "dti_v2" / "dti_preprocess_table.csv"
OUT = ROOT / "data" / "interim" / "mri_labels_v2.csv"


def digits(value: object) -> str:
    return re.sub(r"\D", "", str(value))


def main() -> None:
    res = pd.read_csv(RESULTS, dtype=str).fillna("")
    res = res[res["status"] == "ok"].drop_duplicates("subject_id", keep="last")
    search_file = sorted((ROOT / "data/raw/ida").glob("idaSearch_*.csv"))[-1]
    search = pd.read_csv(search_file, dtype=str)
    search["img"] = search["Image ID"].map(digits)
    by_image = search.drop_duplicates("img").set_index("img")

    rows, not_found = [], 0
    for r in res.itertuples():
        img = digits(r.image_id)
        if img not in by_image.index:
            not_found += 1
            continue
        s = by_image.loc[img]
        rows.append(
            {
                "Subject ID": r.subject_id,
                "Visit": s["Visit"],
                "Research Group": s["Research Group"],
                "Sex": s["Sex"],
                "Age": s["Age"],
                "Study Date": s["Study Date"],
            }
        )
    labels = pd.DataFrame(rows)
    other = labels[~labels["Research Group"].isin(["PD", "Control"])]
    labels = labels[labels["Research Group"].isin(["PD", "Control"])]
    blank = labels[["Sex", "Age"]].isna().any(axis=1) | (labels[["Sex", "Age"]] == "").any(axis=1)

    labels.to_csv(OUT, index=False)
    print(f"DTI v2 ok: {len(res)} people")
    print(f"labelled: {len(labels)} {labels['Research Group'].value_counts().to_dict()}")
    print(f"  missing sex or age (training leaves them out): {int(blank.sum())}")
    print(f"  other groups, left out: {len(other)}; DTI series not in the search file: {not_found}")
    ages = pd.to_numeric(labels["Age"], errors="coerce")
    for g in ("PD", "Control"):
        a = ages[labels["Research Group"] == g]
        sex = labels.loc[labels["Research Group"] == g, "Sex"].value_counts().to_dict()
        print(f"  {g}: age {a.mean():.1f} +- {a.std():.1f}, sex {sex}")
    write_manifest(
        OUT,
        manifest(
            "labels",
            COHORT_VERSION,
            inputs={"dti_v2_results": RESULTS, "ida_search": search_file},
            settings={"groups": ["PD", "Control"], "age": "at the visit of the DTI series used"},
            counts={
                "dti_v2_ok": len(res),
                "labelled": len(labels),
                **{g.lower(): int(n) for g, n in labels["Research Group"].value_counts().items()},
                "other_groups_left_out": len(other),
                "series_not_in_search": not_found,
            },
        ),
    )
    print(f"wrote {OUT.relative_to(ROOT)} ({COHORT_VERSION})")


if __name__ == "__main__":
    main()
