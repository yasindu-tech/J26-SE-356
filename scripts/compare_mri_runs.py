"""Put MRI training runs side by side: main-model AUC per set, by harmonisation and features.

Reads data/processed/results/*/results.json (and manifest.json where present). Aggregate
numbers only, no subject data. Used for the leakage experiment and docs/mri/versions.md.

    python scripts/compare_mri_runs.py                    # every run
    python scripts/compare_mri_runs.py --feature-set fs3  # runs on feature set fs3 only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "processed" / "results"
MAIN = {"t1": "lgbm_t1", "dti": "lgbm_dti", "paired": "lgbm_t1dti"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--feature-set", help="only runs whose features are this set (fs1, fs2...)")
    args = ap.parse_args()
    rows = []
    for f in sorted(RESULTS.glob("*/results.json")):
        res = json.loads(f.read_text())
        st = res.get("settings", {})
        fsets = st.get("feature_sets", {})
        fs = fsets.get("t1") or fsets.get("dti") or "fs1 (before manifests)"
        if args.feature_set and fs != args.feature_set:
            continue
        mode = st.get("harmonisation", "strict")
        for s in res["sets"]:
            m = next((x for x in s["models"] if x["model"] == MAIN.get(s["name"])), None)
            if m is None:
                continue
            gates = all(g["passed"] for g in s["site_gate"].values())
            perm = bool(s.get("permutation") and s["permutation"]["passed"])
            comp = next((c for c in s.get("comparisons", []) if c["against"] == "lgbm_t1"), None)
            rows.append(
                (
                    f.parent.name,
                    fs,
                    mode,
                    s["name"],
                    f"{m['auc_mean']:.3f}",
                    f"{m['auc_ci'][0]:.2f} to {m['auc_ci'][1]:.2f}",
                    "pass" if gates else "FAIL",
                    "pass" if perm else "FAIL",
                    "" if comp is None else f"{comp['auc_difference']:+.3f} ({comp['verdict']})",
                )
            )
    head = (
        "run",
        "features",
        "harmonisation",
        "set",
        "AUC mean",
        "95% CI",
        "site gate",
        "permutation",
        "T1+DTI vs T1",
    )
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    if any(r[2] != "strict" for r in rows):
        print(
            "\nRows with harmonisation other than strict are the leakage experiment: compare "
            "them with the strict rows only; do not quote them as model performance."
        )


if __name__ == "__main__":
    main()
