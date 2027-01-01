"""Check the cloud machine reproduces the Mac's DTI results (run on the Mac).

For every person processed with recipe v2 in both data/processed/dti_v2 (Mac) and
data/processed/dti_cloudcheck (cloud), compares the standard-space FA and MD maps
voxel by voxel inside the brain. Prints only summary numbers, never subject IDs.

Pass rule (a judgement call, stated up front): FA correlation >= 0.99 and median FA
differing by < 0.01 for every person. eddy is not bit-identical across machines
(different CPUs, thread counts and maths libraries), so tiny differences are expected;
large ones mean the setup differs and the cloud results must not be mixed in.

Usage (repo root, venv active, after `sync.sh pullcheck`):
    python models/mri/cloud/compare_recheck.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MAC = REPO_ROOT / "data" / "processed" / "dti_v2"  # recipe v2, run on the Mac
CLOUD = REPO_ROOT / "data" / "processed" / "dti_cloudcheck"
MIN_CORR = 0.99
MAX_MEDIAN_FA_DIFF = 0.01


def load(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float64)


def compare(sid: str, first: Path = MAC, second: Path = CLOUD) -> dict[str, float] | None:
    out: dict[str, float] = {}
    for kind in ("FA", "MD"):
        a = first / sid / f"{sid}_{kind}_mni.nii.gz"
        b = second / sid / f"{sid}_{kind}_mni.nii.gz"
        if not (a.exists() and b.exists()):
            return None
        x, y = load(a), load(b)
        if x.shape != y.shape:
            out[f"{kind}_corr"] = float("nan")
            continue
        brain = (x > 0) & (y > 0)
        out[f"{kind}_corr"] = float(np.corrcoef(x[brain], y[brain])[0, 1])
        if kind == "FA":
            out["median_fa_diff"] = float(abs(np.median(x[brain]) - np.median(y[brain])))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="compare two result folders, person by person")
    ap.add_argument("--first", type=Path, default=MAC, help="default: data/processed/dti_v2")
    ap.add_argument(
        "--second", type=Path, default=CLOUD, help="default: data/processed/dti_cloudcheck"
    )
    args = ap.parse_args(argv)
    if not args.second.is_dir() or not args.first.is_dir():
        print("a results folder is missing - pull the results first")
        return 2
    rows = [
        r
        for d in sorted(args.second.iterdir())
        if d.is_dir() and (r := compare(d.name, args.first, args.second))
    ]
    if not rows:
        print("no person finished on both machines yet")
        return 2
    fa = np.array([r["FA_corr"] for r in rows])
    md = np.array([r["MD_corr"] for r in rows])
    med = np.array([r["median_fa_diff"] for r in rows])
    print(f"people compared: {len(rows)}")
    print(f"FA map correlation: min {np.nanmin(fa):.4f}  mean {np.nanmean(fa):.4f}")
    print(f"MD map correlation: min {np.nanmin(md):.4f}  mean {np.nanmean(md):.4f}")
    print(f"median FA difference: max {np.nanmax(med):.4f}")
    ok = bool(np.all(fa >= MIN_CORR) and np.all(med < MAX_MEDIAN_FA_DIFF))
    print("RESULT:", "PASS - the two folders match" if ok else "FAIL - do not mix; find the cause")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
