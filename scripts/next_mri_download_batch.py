"""Pick the next PPMI subjects to download for the MRI model: T1 + DTI from the same visit.

Reads the IDA search export (data/raw/ida/idaSearch_*.csv), drops every subject already
downloaded or processed (or already listed in an earlier batch), keeps subjects that have a
real 3D T1 and a DTI series on the SAME visit date, and picks a batch that is balanced between
PD and Control and spread across DTI acquisition families (a stand-in for scanner variety,
because the search export has no scanner field). It writes the image IDs to paste into IDA's
"download by image ID" box, and a table saying who was picked and why.

    python scripts/next_mri_download_batch.py --n 10 --out data/interim/dti_next5_image_ids.txt

Every count printed here comes from the files, not from memory. Nothing it reads or writes
is committed: data/ is git-ignored (CLAUDE.md section 4).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEARCH_GLOB = "data/raw/ida/idaSearch_*.csv"

# A 3D T1 that the T1 pipeline can use. "2D GRE-MT", "2D GRE-NM", rs-fMRI and localisers are
# in the same export, so the description decides, not the weighting.
T1_YES = re.compile(
    r"mprage|3d[\s_-]*t1|t1[\s_-]*3d|fspgr|spgr|bravo|t1[\s_-]*weighted|sag.*t1|t1.*sag", re.I
)
T1_NO = re.compile(r"gre|mt\b|nm\b|loc|fmri|bold|flair|t2|pd\b|swi|asl|survey|cal", re.I)

DTI_YES = re.compile(r"dti|dwi|diff", re.I)
# Maps the scanner computed from the diffusion data. They are not the diffusion series, so
# they are never downloaded (our pipeline makes its own FA and MD).
DTI_DERIVED = re.compile(r"adc|(?:^|[_\s])fa(?:$|[_\s])|trace|colfa|color|tensor|_map|exp", re.I)

# Subjects kept out of training on purpose: the two used to test the desktop app end to end.
DEFAULT_HELD_OUT = ("3102", "3104")


def downloaded_subjects() -> set[str]:
    """Subjects already on disk or already converted/processed."""
    seen: set[str] = set()
    for folder in ("data/raw/PPMI", "data/raw/PPMI 2", "data/raw/PPMI 3", "data/processed/nifti"):
        path = ROOT / folder
        if path.is_dir():
            seen.update(p.name for p in path.iterdir() if p.is_dir())
    for table in (ROOT / "data/interim").glob("*conversion*.csv"):
        frame = pd.read_csv(table, usecols=["subject_id"])
        seen.update(str(s) for s in frame["subject_id"].unique())
    return seen


def _digits(image_id: object) -> str:
    """IDA writes an image ID as "I1234567" in some files and 1234567 in others."""
    return re.sub(r"\D", "", str(image_id))


def t1_still_needed() -> dict[str, set[str]]:
    """Subjects whose DTI is converted but who have no converted T1 in any table, with the
    image IDs of the DTI they have (so their T1 is taken from the SAME visit).

    This happens when a download was filtered to DTI only. Without this, such a person counts
    as "downloaded" and their T1 is never listed again. People in the old raw/nifti folders
    are left out: those were downloaded with both kinds."""
    t1: set[str] = set()
    dti: dict[str, set[str]] = {}
    for table in (ROOT / "data/interim").glob("*conversion*.csv"):
        frame = pd.read_csv(table, dtype=str)
        if not {"subject_id", "kind", "status", "image_id"} <= set(frame.columns):
            continue
        ok = frame[frame["status"] == "ok"]
        t1.update(ok.loc[ok["kind"] == "t1", "subject_id"])
        for subject, ids in ok[ok["kind"].str.startswith("dti", na=False)].groupby("subject_id")["image_id"]:
            dti.setdefault(subject, set()).update(_digits(i) for i in ids)
    folders: set[str] = set()
    for folder in ("data/raw/PPMI", "data/raw/PPMI 2", "data/raw/PPMI 3", "data/processed/nifti"):
        path = ROOT / folder
        if path.is_dir():
            folders.update(p.name for p in path.iterdir() if p.is_dir())
    return {s: ids for s, ids in dti.items() if s not in t1 and s not in folders}


def converted_history() -> dict[str, dict[str, set[str]]]:
    """For every subject in a conversion table: the image IDs of their converted T1 and DTI."""
    hist: dict[str, dict[str, set[str]]] = {}
    for table in (ROOT / "data/interim").glob("*conversion*.csv"):
        frame = pd.read_csv(table, dtype=str)
        if not {"subject_id", "kind", "status", "image_id"} <= set(frame.columns):
            continue
        ok = frame[frame["status"] == "ok"]
        for row in ok.itertuples():
            kind = "t1" if row.kind == "t1" else "dti" if str(row.kind).startswith("dti") else None
            if kind:
                entry = hist.setdefault(str(row.subject_id), {"t1": set(), "dti": set()})
                entry[kind].add(_digits(row.image_id))
    return hist


# A v2 failure that a fresh download can fix (a series missing from the download), as opposed
# to a quality-check rejection (motion, alignment, mask), which a re-run would only repeat.
RETRYABLE_FAILURE = re.compile(r"no DTI series|not found|no such file", re.I)


def v2_touched() -> set[str]:
    """People recipe v2 is finished with: a complete v2 result here, an "ok" row in a cloud
    batch's results, or a quality-check rejection. People who failed once because a scan was
    missing from their download are NOT included, so --redo-for-v2 lists them again; after a
    second such failure they are (IDA has nothing better for them)."""
    seen: set[str] = set()
    v2 = ROOT / "data/processed/dti_v2"
    if v2.is_dir():
        seen.update(p.name for p in v2.iterdir() if (p / f"{p.name}_FA_mni.nii.gz").exists())
    retry_failures: dict[str, int] = {}
    for f in (ROOT / "data/interim/cloud").glob("*_results.csv"):
        res = pd.read_csv(f, dtype=str)
        reason = res.get("reason", pd.Series("", index=res.index)).fillna("")
        retryable = (res["status"] != "ok") & reason.str.contains(RETRYABLE_FAILURE)
        seen.update(res.loc[~retryable, "subject_id"])
        for s in res.loc[retryable, "subject_id"]:
            retry_failures[s] = retry_failures.get(s, 0) + 1
    # Failed for missing data twice (the second time after their whole visit was downloaded):
    # IDA has no usable series for them, so they are not listed again.
    seen.update(s for s, n in retry_failures.items() if n >= 2)
    return seen


def already_listed(out: Path) -> set[str]:
    """Subjects in earlier batches this script wrote, so a batch you have not downloaded yet
    is not picked again. The batch being written now is left out of the check."""
    seen: set[str] = set()
    for table in (ROOT / "data/interim").glob("dti_next*_image_ids.csv"):
        if table.resolve() != out.with_suffix(".csv").resolve():
            seen.update(str(s) for s in pd.read_csv(table, usecols=["subject_id"])["subject_id"])
    return seen


def dti_family(description: str) -> str:
    """A coarse acquisition family from the series name, so a batch is not all one protocol."""
    d = description.lower()
    if "gated" in d:
        return "gated"
    if "64dir" in d or "b2000" in d or "b700" in d or "b1000" in d:
        return "multishell_pa"
    if re.search(r"(^|_)(lr|rl)(_|$)", d) or "l-r" in d or "r-l" in d:
        return "lr_rl"
    if "ep2d" in d:
        return "ep2d"
    return "other"


def eligible(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per subject-visit that has a usable 3D T1 and at least one DTI series."""
    frame = frame.copy()
    frame["Subject ID"] = frame["Subject ID"].astype(str)
    desc = frame["Description"].fillna("")
    is_t1 = desc.str.contains(T1_YES) & ~desc.str.contains(T1_NO) & (frame["Modality"] == "MRI")
    is_dti = (
        desc.str.contains(DTI_YES)
        & ~desc.str.contains(r"fmri|bold", case=False)
        & ~desc.str.contains(DTI_DERIVED)
    )
    keys = ["Subject ID", "Visit", "Study Date"]
    both = frame[is_t1][keys].drop_duplicates().merge(frame[is_dti][keys].drop_duplicates(), on=keys)
    rows = []
    for _, key in both.iterrows():
        m = (
            (frame["Subject ID"] == key["Subject ID"])
            & (frame["Visit"] == key["Visit"])
            & (frame["Study Date"] == key["Study Date"])
        )
        t1_ids = frame[m & is_t1]
        dti_ids = frame[m & is_dti]
        first = frame[m].iloc[0]
        rows.append(
            {
                "subject_id": key["Subject ID"],
                "group": first["Research Group"],
                "sex": first["Sex"],
                "age": first["Age"],
                "visit": key["Visit"],
                "study_date": key["Study Date"],
                "t1_ids": list(t1_ids["Image ID"].astype(str)),
                "t1_desc": t1_ids["Description"].iloc[0],
                "dti_ids": list(dti_ids["Image ID"].astype(str)),
                "dti_desc": ", ".join(sorted(set(dti_ids["Description"]))),
                "dti_family": dti_family(dti_ids["Description"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def near_visit_pairs(frame: pd.DataFrame, exclude: set[str], max_months: int) -> dict:
    """Count people who have NO same-visit 3D T1 + DTI pair but do have a 3D T1 and a DTI
    from different visits at most `max_months` apart. Counts only: nothing per person is
    printed or written, because the search export is participant-level PPMI data.

    `exclude` = subjects that already have a same-visit pair, or are downloaded, processed,
    held out or listed. A study date that cannot be parsed is counted as missing, never as a
    match.
    """
    frame = frame.copy()
    frame["Subject ID"] = frame["Subject ID"].astype(str)
    desc = frame["Description"].fillna("")
    is_t1 = desc.str.contains(T1_YES) & ~desc.str.contains(T1_NO) & (frame["Modality"] == "MRI")
    is_dti = (
        desc.str.contains(DTI_YES)
        & ~desc.str.contains(r"fmri|bold", case=False)
        & ~desc.str.contains(DTI_DERIVED)
    )
    frame["date"] = pd.to_datetime(frame["Study Date"], format="%m/%d/%Y", errors="coerce")
    max_days = max_months * 30.44
    groups: dict[str, int] = {}
    gaps: dict[str, list[float]] = {}
    unparsed = 0
    t1 = frame[is_t1 & ~frame["Subject ID"].isin(exclude)]
    dti = frame[is_dti & ~frame["Subject ID"].isin(exclude)]
    for subject, t1_rows in t1.groupby("Subject ID"):
        dti_rows = dti[dti["Subject ID"] == subject]
        if dti_rows.empty:
            continue
        t1_dates = t1_rows["date"].dropna().unique()
        dti_dates = dti_rows["date"].dropna().unique()
        if len(t1_dates) == 0 or len(dti_dates) == 0:
            unparsed += 1
            continue
        best = min(abs((a - b).days) for a in t1_dates for b in dti_dates)
        if best <= max_days:
            group = str(t1_rows["Research Group"].iloc[0])
            groups[group] = groups.get(group, 0) + 1
            gaps.setdefault(group, []).append(best / 30.44)
    return {"counts": groups, "gaps": gaps, "unparsed_dates": unparsed}


def pick(candidates: pd.DataFrame, n: int, wanted: dict[str, int] | None = None) -> pd.DataFrame:
    """Baseline visit first, one visit per subject, then balance PD/Control and DTI families."""
    candidates = candidates.assign(order=candidates["visit"].map(lambda v: 0 if v == "Baseline" else 1))
    candidates = candidates.sort_values(["order", "subject_id"]).drop_duplicates("subject_id")
    chosen = []
    wanted = wanted or {"PD": n // 2, "Control": n // 2}
    for group in ("PD", "Control"):
        pool = candidates[candidates["group"] == group]
        # Round-robin over DTI families so the batch is not one protocol.
        buckets = {f: list(p.itertuples(index=False)) for f, p in pool.groupby("dti_family")}
        taken = 0
        while taken < wanted[group] and any(buckets.values()):
            for family in sorted(buckets):
                if buckets[family] and taken < wanted[group]:
                    chosen.append(buckets[family].pop(0))
                    taken += 1
    if not chosen:
        return candidates.iloc[0:0].drop(columns=["order"])
    return pd.DataFrame(chosen).drop(columns=["order"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=10, help="subjects in the batch (half PD, half Control)")
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=list(DEFAULT_HELD_OUT),
        help="subject IDs to keep out (default: the two app-test subjects)",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/interim/dti_next5_image_ids.txt")
    parser.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="also write the batch as small files of this many subjects each (for slow links)",
    )
    parser.add_argument(
        "--near-visit-months",
        type=int,
        default=0,
        help="count only: people with no same-visit pair whose 3D T1 and DTI are at most this "
        "many months apart (prints totals and exits; no batch is written)",
    )
    parser.add_argument(
        "--redo-for-v2",
        action="store_true",
        help="also list people downloaded before (processed on the Mac with recipe v1, or never "
        "DTI-processed) who have no v2 result yet: their DTI again, plus their T1 if it was never "
        "converted, from the visit they already have (so every person ends up on the same recipe)",
    )
    parser.add_argument(
        "--ignore-old-lists",
        action="store_true",
        help="with --redo-for-v2: do not skip people only because an earlier ID list named them or "
        "an old raw/nifti folder holds them; everyone not yet through v2 can be picked",
    )
    parser.add_argument(
        "--missing-from",
        type=Path,
        help="an earlier list's .csv (e.g. data/interim/dti_next13_image_ids.csv): list again "
        "exactly its 'new' people who never arrived (no converted scans), and pick nobody else",
    )
    parser.add_argument("--pd", type=int, help="new PD subjects (overrides --n for PD)")
    parser.add_argument("--controls", type=int, help="new Control subjects (overrides --n)")
    args = parser.parse_args()
    args.out = args.out if args.out.is_absolute() else ROOT / args.out

    search = sorted(ROOT.glob(SEARCH_GLOB))[-1]
    frame = pd.read_csv(search)
    need_t1 = {s: ids for s, ids in t1_still_needed().items() if s not in set(args.exclude)}
    have = (downloaded_subjects() | set(args.exclude) | already_listed(args.out)) - set(need_t1)
    everything = eligible(frame)
    candidates = everything[~everything["subject_id"].isin(have) & ~everything["subject_id"].isin(need_t1)]

    # T1 only, for people whose DTI is already converted: the visit whose DTI they have.
    t1_rows = everything[everything["subject_id"].isin(need_t1)]
    t1_rows = t1_rows[
        pd.Series(
            [bool(set(map(_digits, r.dti_ids)) & need_t1[r.subject_id]) for r in t1_rows.itertuples()],
            index=t1_rows.index,
            dtype=bool,
        )
    ].drop_duplicates("subject_id")
    t1_only_ids = [i for ids in t1_rows["t1_ids"] for i in ids]

    print(f"search file: {search.name}")
    print(f"subjects with a 3D T1 and DTI on the same visit: {everything.subject_id.nunique()}")
    print(f"  downloaded, processed, held out or already listed: {everything[everything.subject_id.isin(have)].subject_id.nunique()}")
    print(f"  still available: {candidates.subject_id.nunique()}  {candidates.drop_duplicates('subject_id').group.value_counts().to_dict()}")

    if args.near_visit_months > 0:
        same_visit = set(everything["subject_id"])
        result = near_visit_pairs(frame, same_visit | have, args.near_visit_months)
        print(
            f"\nno same-visit pair, but 3D T1 and DTI within {args.near_visit_months} months "
            f"(not already downloaded, processed, held out or listed): {result['counts']}"
        )
        for group, values in sorted(result["gaps"].items()):
            values = sorted(values)
            print(f"  {group}: gap between the T1 and DTI visits, median {values[len(values) // 2]:.1f} months, max {values[-1]:.1f}")
        print(f"  people skipped because a study date could not be read: {result['unparsed_dates']}")
        return

    redo_rows = everything.iloc[0:0]
    redo_ids: list[str] = []
    if args.redo_for_v2:
        hist = converted_history()
        touched = v2_touched()
        redo = {
            s for s in hist if s not in touched and s not in set(args.exclude) and s not in need_t1
        }
        rows = everything[everything["subject_id"].isin(redo)]
        rows = rows.assign(order=rows["visit"].map(lambda v: 0 if v == "Baseline" else 1))
        rows = rows.sort_values(["order", "subject_id"])
        have_ids = {s: hist[s]["t1"] | hist[s]["dti"] for s in redo}
        match = [
            bool(set(map(_digits, [*r.t1_ids, *r.dti_ids])) & have_ids[r.subject_id])
            for r in rows.itertuples()
        ]
        redo_rows = rows[pd.Series(match, index=rows.index, dtype=bool)]
        redo_rows = redo_rows.drop_duplicates("subject_id").drop(columns=["order"])
        no_t1 = redo_rows["subject_id"].map(lambda s: not hist[s]["t1"])
        for row, add_t1 in zip(redo_rows.itertuples(), no_t1, strict=True):
            redo_ids += [*row.dti_ids, *(row.t1_ids if add_t1 else [])]
        done = everything[everything["subject_id"].isin(touched)].drop_duplicates("subject_id")
        print(f"\nalready through v2 (ok, or rejected by a quality check): {len(done)} people {done.group.value_counts().to_dict()}")
        print(f"\ndownloaded before, no v2 result yet (--redo-for-v2): {len(redo)} people")
        print(
            f"  found on the same visit as their earlier download: {len(redo_rows)} people "
            f"{redo_rows.group.value_counts().to_dict()}, {len(redo_ids)} image IDs "
            f"(DTI for all; T1 too for {int(no_t1.sum())})"
        )
        if len(redo_rows) < len(redo):
            print(
                f"  not in the same-visit list of the search file (left out): "
                f"{len(redo) - len(redo_rows)} people"
            )
        if args.ignore_old_lists:
            listed = already_listed(args.out)
            folders = downloaded_subjects() - set(hist)
            handled = touched | set(redo_rows["subject_id"]) | set(need_t1) | set(args.exclude)
            others = set(everything["subject_id"]) - handled
            print("\nwhy people were not available before (--ignore-old-lists):")
            for label, group_set in (
                ("named in an earlier ID list only", (others & listed) - folders),
                ("in an old raw/nifti folder, no conversion table", others & folders),
            ):
                rows = everything[everything["subject_id"].isin(group_set)]
                rows = rows.drop_duplicates("subject_id")
                print(f"  {label}: {len(rows)} {rows.group.value_counts().to_dict()}")
            candidates = everything[~everything["subject_id"].isin(handled)]
            print(
                f"  now available as new people: {candidates.subject_id.nunique()} "
                f"{candidates.drop_duplicates('subject_id').group.value_counts().to_dict()}"
            )

    print(f"\nDTI converted but no T1 yet: {len(need_t1)} people")
    print(f"  T1 found on the same visit as their DTI: {len(t1_rows)} people, {len(t1_only_ids)} image IDs (added to this list)")
    if len(t1_rows) < len(need_t1):
        print(f"  no same-visit T1 found in the search file: {len(need_t1) - len(t1_rows)} people")

    wanted = {
        "PD": args.n // 2 if args.pd is None else args.pd,
        "Control": args.n // 2 if args.controls is None else args.controls,
    }
    if args.missing_from:
        earlier = pd.read_csv(args.missing_from, dtype=str)
        if "listed_for" in earlier.columns:
            earlier = earlier[earlier["listed_for"] == "new"]
        arrived = set(converted_history())
        never = set(earlier["subject_id"]) - arrived - set(args.exclude)
        batch = everything[everything["subject_id"].isin(never)]
        batch = batch.assign(order=batch["visit"].map(lambda v: 0 if v == "Baseline" else 1))
        batch = batch.sort_values(["order", "subject_id"]).drop_duplicates("subject_id")
        batch = batch.drop(columns=["order"])
        print(
            f"\n--missing-from {args.missing_from.name}: {len(set(earlier['subject_id']))} new "
            f"people listed there, {len(never)} never arrived "
            f"{batch.group.value_counts().to_dict()}"
        )
    else:
        batch = pick(candidates, args.n, wanted)
    ids = t1_only_ids + redo_ids + [i for _, row in batch.iterrows() for i in (*row["t1_ids"], *row["dti_ids"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(",".join(ids) + "\n")
    table = args.out.with_suffix(".csv")
    listed = pd.concat(
        [
            t1_rows.assign(dti_ids=[[] for _ in range(len(t1_rows))], listed_for="t1_only"),
            redo_rows.assign(listed_for="redo_for_v2"),
            batch.assign(listed_for="new"),
        ],
        ignore_index=True,
    )
    listed.assign(t1_ids=listed.t1_ids.map(",".join), dti_ids=listed.dti_ids.map(",".join)).to_csv(
        table, index=False
    )

    if args.chunk > 0 and (t1_only_ids or redo_ids):
        extra = args.out.with_name(f"{args.out.stem}_part0_redo.txt")
        extra.write_text(",".join(t1_only_ids + redo_ids) + "\n")
        print(f"  {extra.name}: redo / T1-only people ({len(t1_only_ids) + len(redo_ids)} IDs)")
    if args.chunk > 0:
        for start in range(0, len(batch), args.chunk):
            part = batch.iloc[start : start + args.chunk]
            part_ids = [i for _, row in part.iterrows() for i in (*row["t1_ids"], *row["dti_ids"])]
            name = args.out.with_name(f"{args.out.stem}_part{start // args.chunk + 1}.txt")
            name.write_text(",".join(part_ids) + "\n")
            print(f"  {name.name}: {len(part)} subjects ({len(part_ids)} IDs)")

    print(f"\nnew people (T1 + DTI): {len(batch)} subjects {batch.group.value_counts().to_dict()}, {len(ids)} image IDs in total")
    print(f"DTI families: {batch.dti_family.value_counts().to_dict()}")
    def shown(path: Path) -> str:
        return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)

    print(f"wrote {shown(args.out)} and {shown(table)}")


if __name__ == "__main__":
    main()
