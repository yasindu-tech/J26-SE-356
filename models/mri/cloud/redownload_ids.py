"""Write the IDA image IDs of DTI scans that must be downloaded again (run on the Mac).

People whose DTI was converted once, but whose NIfTI/bval/bvec files were later deleted
(older runs used --delete-inputs) and who are not yet finished with recipe v2. Their
DTI image IDs come from the conversion tables, so the same series are fetched again.

Writes (all under data/, never committed; nothing identifying is printed):
    data/interim/cloud/redownload_image_ids.txt        every ID, comma-separated
    data/interim/cloud/redownload_image_ids_partN.txt  the same in parts of --part-size
    data/interim/cloud/redownload_test_image_ids.txt   the first --test people only

Open a file, copy its contents, and paste them into IDA's image-ID search box.

Usage (repo root, venv active):
    python models/mri/cloud/redownload_ids.py
    python models/mri/cloud/redownload_ids.py --test 3 --part-size 60
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "models" / "mri" / "src"))
from make_batch import (  # noqa: E402
    DEFAULT_DONE,
    OUT_DIR,
    default_tables,
    has_all_inputs,
    read_tables,
)
from preprocess_dti import final_outputs_exist  # noqa: E402


def image_number(image_id: str) -> str:
    """IDA wants the bare number: 'I1234567' -> '1234567'."""
    return str(image_id).strip().lstrip("Ii")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--test", type=int, default=3, help="people in the small test file")
    ap.add_argument("--part-size", type=int, default=60, help="IDs per part file")
    args = ap.parse_args(argv)

    tables = default_tables()
    if not tables:
        print("no conversion tables found in data/interim")
        return 2
    df = read_tables(tables)
    dti = df[(df["status"] == "ok") & (df["kind"] == "dti")]

    need: list[str] = []
    for sid, rows in dti.groupby("subject_id"):
        if final_outputs_exist(DEFAULT_DONE / str(sid), str(sid)):
            continue
        if not has_all_inputs(rows):
            need.append(str(sid))
    need.sort()

    rows = dti[dti["subject_id"].astype(str).isin(need)]
    ids_by_person = {
        s: [image_number(i) for i in r["image_id"]] for s, r in rows.groupby("subject_id")
    }
    all_ids = [i for s in need for i in ids_by_person.get(s, [])]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "redownload_image_ids.txt").write_text(",".join(all_ids) + "\n")
    for old in OUT_DIR.glob("redownload_image_ids_part*.txt"):
        old.unlink()
    parts = [all_ids[i : i + args.part_size] for i in range(0, len(all_ids), args.part_size)]
    for n, part in enumerate(parts, start=1):
        (OUT_DIR / f"redownload_image_ids_part{n}.txt").write_text(",".join(part) + "\n")
    test_ids = [i for s in need[: args.test] for i in ids_by_person.get(s, [])]
    (OUT_DIR / "redownload_test_image_ids.txt").write_text(",".join(test_ids) + "\n")

    print(f"people to download again: {len(need)}  (DTI image IDs: {len(all_ids)})")
    print(f"test file: {min(args.test, len(need))} people, {len(test_ids)} image IDs")
    print(f"part files: {len(parts)} (up to {args.part_size} IDs each)")
    print(f"written to {OUT_DIR.relative_to(REPO_ROOT)}/redownload_*.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
