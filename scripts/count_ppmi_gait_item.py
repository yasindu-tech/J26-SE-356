"""Count PPMI people by MDS-UPDRS walking item (3.10) level, PD vs healthy, for the gait strength table.

Why: the gait module gives a level (0, 1, 2-3), and it was trained on people with Parkinson's
only, so its own runs have no healthy walkers to build a strength table from (contract v1.3
needs both groups). PPMI has the clinician's walking-item rating for PD *and* healthy people,
so this script counts how often each level happens in each group.

What it is and is not:
- The walking item is used here only as a **label-side** bin (CLAUDE.md 3.1 allows clinician
  ratings as labels and stratification). It is never a model input: at app time the level comes
  from the gait model, from video.
- A table built from the clinician's level overstates how strong the *app's* level is, because the
  gait model gets the level wrong quite often. Pass ``--confusion`` (the gait model's held-out
  confusion matrix) to convert the table into "strength of the level the app says". Without it
  the output is marked ``"usable_in_app": false``.

Privacy (PPMI DUA v6.0): Claude must not read participant-level PPMI files. This script is run by
the user on their Mac and prints counts only, never an ID or a row.

    python scripts/count_ppmi_gait_item.py \
        --updrs3 <path to MDS-UPDRS_Part_III csv> \
        --status <path to Participant_Status csv> \
        [--confusion models/gait/artifacts/confusion_heldout.json] \
        --out models/gait/artifacts/strength_tables/strength_table_gait.json

Rules (same spirit as contract v1.3):
- Baseline visit only (EVENT_ID == BL), one row per person; a person with two BL rows is refused.
- Rows marked as rated in the ON medication state are left out (stratification, not input).
- A blank walking item is **missing**, never 0 (CLAUDE.md 3.6).
- Levels 2, 3 and 4 are pooled as "2-3", to match the gait module's output.
- A level with fewer than 10 people in total is merged into the level below it.
- Strength = (PD share)/(HC share) with +0.5 correction; 95% range by the Simel 1991 log method.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models/mri/src"))
import strength_table as st  # noqa: E402

LEVELS = ("0", "1", "2-3")
PD_CODES = {"1", "parkinson's disease", "pd"}
HC_CODES = {"2", "healthy control", "hc"}
CONTRACT = "1.3"


class GaitCountError(ValueError):
    """The input does not meet the counting rules."""


def _need(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise GaitCountError(
            f"{what}: missing column(s) {missing}. Columns present: {sorted(df.columns)}. "
            "Pass the right names with the --*-col options."
        )


def level_of(value: str) -> str | None:
    """Walking-item value to a level; blank or non-numeric is missing (None), never 0."""
    v = str(value).strip()
    if v == "" or v.lower() == "nan":
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    if x not in (0, 1, 2, 3, 4):
        return None
    return "0" if x == 0 else "1" if x == 1 else "2-3"


def group_of(value: str) -> str | None:
    v = str(value).strip().lower()
    return "pd" if v in PD_CODES else "hc" if v in HC_CODES else None


def baseline_levels(
    updrs3: pd.DataFrame,
    status: pd.DataFrame,
    *,
    id_col: str = "PATNO",
    event_col: str = "EVENT_ID",
    item_col: str = "NP3GAIT",
    state_col: str = "PDSTATE",
    cohort_col: str = "COHORT",
    baseline: str = "BL",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One row per person: group and walking level. Returns the rows and counts of what was dropped."""
    _need(updrs3, [id_col, event_col, item_col], "MDS-UPDRS Part III")
    _need(status, [id_col, cohort_col], "Participant status")
    drops: dict[str, int] = {}
    u = updrs3.astype(str)
    u = u[u[event_col].str.strip() == baseline]
    if state_col in u.columns:
        on = u[state_col].str.strip().str.upper() == "ON"
        drops["rated_in_ON_state"] = int(on.sum())
        u = u[~on]
    dup = u[id_col].duplicated(keep=False)
    if dup.any():
        raise GaitCountError(
            f"{int(u.loc[dup, id_col].nunique())} people have more than one baseline row "
            "left after removing ON-state rows; decide which rating counts before building a table."
        )
    u = u.assign(level=u[item_col].map(level_of))
    drops["walking_item_missing"] = int(u["level"].isna().sum())
    u = u.dropna(subset=["level"])
    s = status.astype(str).drop_duplicates(subset=[id_col])
    s = s.assign(group=s[cohort_col].map(group_of))
    m = u.merge(s[[id_col, "group"]], on=id_col, how="left")
    drops["not_pd_or_hc_or_no_status"] = int(m["group"].isna().sum())
    m = m.dropna(subset=["group"])
    return m[[id_col, "group", "level"]].reset_index(drop=True), drops


def count_table(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n_pd = np.array([int(((rows.group == "pd") & (rows.level == lv)).sum()) for lv in LEVELS])
    n_hc = np.array([int(((rows.group == "hc") & (rows.level == lv)).sum()) for lv in LEVELS])
    if n_pd.sum() == 0 or n_hc.sum() == 0:
        raise GaitCountError("Both groups are needed: PD and healthy control.")
    return n_pd, n_hc


def merge_small(
    labels: list[str], n_pd: np.ndarray, n_hc: np.ndarray, min_total: int = st.MIN_PER_BAND
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """Merge any level with fewer than min_total people into the level below it."""
    labels, n_pd, n_hc = list(labels), list(n_pd), list(n_hc)
    notes: list[str] = []
    i = len(labels) - 1
    while i > 0:
        if n_pd[i] + n_hc[i] < min_total:
            notes.append(
                f"level {labels[i]} had {n_pd[i] + n_hc[i]} people; merged into {labels[i - 1]}"
            )
            labels[i - 1] = f"{labels[i - 1]}+{labels[i]}"
            n_pd[i - 1] += n_pd.pop(i)
            n_hc[i - 1] += n_hc.pop(i)
            labels.pop(i)
        i -= 1
    if n_pd[0] + n_hc[0] < min_total and len(labels) > 1:
        notes.append(f"level {labels[0]} had {n_pd[0] + n_hc[0]} people; merged into {labels[1]}")
        labels[1] = f"{labels[0]}+{labels[1]}"
        n_pd[1] += n_pd.pop(0)
        n_hc[1] += n_hc.pop(0)
        labels.pop(0)
    return labels, np.array(n_pd), np.array(n_hc), notes


def level_strengths(n_pd: np.ndarray, n_hc: np.ndarray) -> np.ndarray:
    k = len(n_pd)
    sp = (n_pd + st.CORRECTION) / (n_pd.sum() + st.CORRECTION * k)
    sh = (n_hc + st.CORRECTION) / (n_hc.sum() + st.CORRECTION * k)
    return sp / sh


def through_confusion(n_pd: np.ndarray, n_hc: np.ndarray, confusion: np.ndarray) -> np.ndarray:
    """Strength of the level the app *says*.

    confusion[j, l] = P(app says level l | clinician level j), rows sum to 1, held-out only.
    P(app says l | PD) = sum_j P(j | PD) * confusion[j, l]; same for HC.
    """
    c = np.asarray(confusion, dtype=float)
    if c.shape != (len(n_pd), len(n_pd)) or not np.allclose(c.sum(axis=1), 1, atol=1e-6):
        raise GaitCountError(
            "Confusion matrix must be square over the same levels, rows summing to 1."
        )
    k = len(n_pd)
    p_pd = (n_pd + st.CORRECTION) / (n_pd.sum() + st.CORRECTION * k)
    p_hc = (n_hc + st.CORRECTION) / (n_hc.sum() + st.CORRECTION * k)
    return (p_pd @ c) / (p_hc @ c)


def build_table(rows: pd.DataFrame, confusion: np.ndarray | None = None, source: str = "") -> dict:
    n_pd, n_hc = count_table(rows)
    labels, n_pd, n_hc, notes = merge_small(list(LEVELS), n_pd, n_hc)
    s = level_strengths(n_pd, n_hc)
    lo, hi = st.ranges(n_pd, n_hc)
    table = {
        "contract_version": CONTRACT,
        "module": "gait",
        "sub_model": "ppmi_walking_item",
        "band_rule": "MDS-UPDRS 3.10 walking item level at baseline (clinician rating); label-side bins",
        "interval_method": "Simel 1991 log method, +0.5 correction",
        "merge_notes": notes,
        "source": source,
        "levels": [
            {
                "level": lab,
                "n_pd": int(a),
                "n_hc": int(b),
                "strength": round(float(x), 4),
                "ci_low": round(float(y), 4),
                "ci_high": round(float(z), 4),
            }
            for lab, a, b, x, y, z in zip(labels, n_pd, n_hc, s, lo, hi, strict=True)
        ],
        "usable_in_app": False,
        "warning": "Strengths of the clinician's level. The app's level is often wrong; "
        "use the confusion-adjusted strengths before plugging into the combining rule.",
    }
    if confusion is not None:
        if len(labels) != len(LEVELS):
            raise GaitCountError(
                "Levels were merged; merge the confusion matrix the same way first."
            )
        adj = through_confusion(n_pd, n_hc, confusion)
        table["app_level_strengths"] = [round(float(x), 4) for x in adj]
        table["usable_in_app"] = True
        table["warning"] = (
            "Confusion-adjusted; assumes the gait model errs the same way on healthy walkers as on "
            "PD walkers, which was never measured (it saw no healthy walkers)."
        )
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--updrs3", type=Path, required=True)
    ap.add_argument("--status", type=Path, required=True)
    ap.add_argument("--confusion", type=Path, help="JSON {'matrix': 3x3, rows = clinician level}")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--id-col", default="PATNO")
    ap.add_argument("--event-col", default="EVENT_ID")
    ap.add_argument("--item-col", default="NP3GAIT")
    ap.add_argument("--state-col", default="PDSTATE")
    ap.add_argument("--cohort-col", default="COHORT")
    a = ap.parse_args()
    rows, drops = baseline_levels(
        pd.read_csv(a.updrs3, dtype=str, keep_default_na=False),
        pd.read_csv(a.status, dtype=str, keep_default_na=False),
        id_col=a.id_col,
        event_col=a.event_col,
        item_col=a.item_col,
        state_col=a.state_col,
        cohort_col=a.cohort_col,
    )
    conf = None
    if a.confusion:
        conf = np.array(json.loads(a.confusion.read_text())["matrix"], dtype=float)
    table = build_table(rows, conf, source=f"{a.updrs3.name}; {a.status.name}")
    print("Left out:", ", ".join(f"{k} {v}" for k, v in drops.items()))
    print(f"{'level':<8}{'PD':>6}{'HC':>6}{'strength':>10}  95% range")
    for lv in table["levels"]:
        print(
            f"{lv['level']:<8}{lv['n_pd']:>6}{lv['n_hc']:>6}{lv['strength']:>10.2f}"
            f"  {lv['ci_low']:.2f}-{lv['ci_high']:.2f}"
        )
    for n in table["merge_notes"]:
        print("merge:", n)
    if "app_level_strengths" in table:
        print("app-level strengths:", table["app_level_strengths"])
    print("usable_in_app:", table["usable_in_app"])
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(table, indent=2))
        print("wrote", a.out.relative_to(ROOT) if a.out.is_relative_to(ROOT) else a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
