"""Pick the next batch of people for the cloud machine (run on the Mac).

Reads every conversion table (data/interim/mri_conversion_table.csv and each download
batch's data/interim/dti_*_conversion.csv), keeps people with a converted DTI series who are not
finished yet in data/processed/dti_v2 (recipe v2), and writes two files for the batch:

    data/interim/cloud/<name>_table.csv   the batch's rows, given to preprocess_dti.py --table
    data/interim/cloud/<name>_files.txt   every NIfTI/bval/bvec/json file to upload (repo-relative)

Both stay under data/, so they are never committed. Only counts are printed, never
subject IDs.

Usage (repo root, venv active):
    python models/mri/cloud/make_batch.py --name batch01 --size 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "models" / "mri" / "src"))
from preprocess_dti import final_outputs_exist  # noqa: E402

INTERIM = REPO_ROOT / "data" / "interim"
DEFAULT_DONE = REPO_ROOT / "data" / "processed" / "dti_v2"  # recipe v2 results
OUT_DIR = REPO_ROOT / "data" / "interim" / "cloud"
SIDECARS = (".nii.gz", ".bval", ".bvec", ".json")


def sibling_files(nifti_rel: str) -> list[str]:
    """The NIfTI and the files dcm2niix wrote beside it, repo-relative."""
    stem = nifti_rel.removesuffix(".nii.gz")
    return [stem + sfx for sfx in SIDECARS]


def default_tables() -> list[Path]:
    """All conversion tables, oldest first, so a later re-conversion wins (e.g. a GE redo)."""
    found = [INTERIM / "mri_conversion_table.csv", *INTERIM.glob("dti_*_conversion.csv")]
    return sorted((t for t in found if t.exists()), key=lambda t: t.stat().st_mtime)


def read_tables(tables: list[Path]) -> pd.DataFrame:
    """One row per converted series; when a series was converted twice, the newest table wins."""
    df = pd.concat([pd.read_csv(t, dtype=str) for t in tables], ignore_index=True)
    return df.drop_duplicates(subset=["subject_id", "image_id"], keep="last")


def has_all_inputs(rows: pd.DataFrame) -> bool:
    """True when every converted DTI series of this person still has its NIfTI, bval and bvec.

    A person missing any series is left out: the pipeline picks one series per person from
    those it can read, so a deleted series could make it pick a different one than before.
    """
    for rel in rows["nifti_path"]:
        for f in sibling_files(rel):
            if not f.endswith(".json") and not (REPO_ROOT / f).exists():
                return False
    return True


def already_in_batches(out_dir: Path, current: str) -> set[str]:
    """People already put in an earlier batch file, so two batches never overlap."""
    seen: set[str] = set()
    for f in out_dir.glob("*_table.csv"):
        if f.name != f"{current}_table.csv":
            seen.update(pd.read_csv(f, dtype=str)["subject_id"].unique())
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="batch name, e.g. batch01")
    ap.add_argument("--size", type=int, default=40, help="people in this batch")
    ap.add_argument(
        "--table",
        type=Path,
        action="append",
        default=None,
        help="conversion table (repeatable); default: every table in data/interim",
    )
    ap.add_argument("--done-dir", type=Path, default=DEFAULT_DONE)
    ap.add_argument(
        "--allow-overlap",
        action="store_true",
        help="also pick people already listed in an earlier batch (e.g. to retry a lost batch)",
    )
    ap.add_argument(
        "--recheck",
        action="store_true",
        help="instead pick people ALREADY finished on the Mac whose inputs still exist, to "
        "check the cloud gives the same results (run them into a separate folder)",
    )
    args = ap.parse_args(argv)

    tables = args.table or default_tables()
    if not tables:
        print("no conversion tables found in data/interim")
        return 2
    df = read_tables(tables)
    print(f"conversion tables read: {len(tables)}")
    dti = df[(df["status"] == "ok") & (df["kind"] == "dti")]
    people = sorted(dti["subject_id"].unique())
    done = {s for s in people if final_outputs_exist(args.done_dir / s, s)}
    earlier = set() if args.allow_overlap else already_in_batches(OUT_DIR, args.name)
    complete = {s for s, rows in dti.groupby("subject_id") if has_all_inputs(rows)}
    if args.recheck:
        todo = [s for s in people if s in done and s in complete]
        earlier = set()
    else:
        todo = [s for s in people if s not in done and s not in earlier and s in complete]
    need_download = [s for s in people if s not in done and s not in complete]
    batch = todo[: args.size]

    print(f"people with converted DTI: {len(people)}")
    print(f"already finished on this Mac: {len(done)}")
    print(f"already in an earlier batch file: {len(earlier & set(people))}")
    print(f"left out, input files deleted (download + convert again): {len(need_download)}")
    print(f"ready to process: {len(todo)}  -> this batch: {len(batch)}")
    if not batch:
        print("nothing to do")
        return 0

    rows = dti[dti["subject_id"].isin(batch)]
    files: list[str] = []
    missing = 0
    total_bytes = 0
    for rel in rows["nifti_path"]:
        for f in sibling_files(rel):
            p = REPO_ROOT / f
            if p.exists():
                files.append(f)
                total_bytes += p.stat().st_size
            elif not f.endswith(".json"):  # json is optional, the rest is required
                missing += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table_out = OUT_DIR / f"{args.name}_table.csv"
    files_out = OUT_DIR / f"{args.name}_files.txt"
    rows.to_csv(table_out, index=False)
    files_out.write_text("\n".join(files + [str(table_out.relative_to(REPO_ROOT))]) + "\n")

    print(f"DTI series in batch: {len(rows)}   files to upload: {len(files) + 1}")
    print(f"upload size: {total_bytes / 1e9:.2f} GB")
    if missing:
        print(f"WARNING: {missing} required files are missing on this Mac (deleted inputs?)")
    print(f"wrote {table_out.relative_to(REPO_ROOT)}")
    print(f"wrote {files_out.relative_to(REPO_ROOT)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
