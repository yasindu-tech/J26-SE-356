---
tags: [architecture, area/fusion, contract]
assigned_to:
reviewed_by:
---

# Score and Strength-Table Contract (v1.3)

> **Doc update (1 Jan 2027, rules unchanged, tables built under v1.3 stay valid):** Part C now
> points to the walking script that exists; Part A explains what `model_version` must be;
> Part D says where tables live and how they are shared; Part E embeds the current reference
> code (it stamps `contract_version: "1.3"`; tables stamped `"1"` by the older copy must be
> rebuilt, or the app refuses them).

> **Changes in v1.3 (1 Jan 2027):** strengths must rise with the score. If a band's strength
> is lower than the band below it, the two are merged and recomputed until they rise (pool
> adjacent violators). Found on the real MRI table: two middle bands came out x1.17 then
> x1.00, with almost fully overlapping ranges.


> **Changes in v1.2 (1 Jan 2027, from the first real MRI tables):**
> 1. Band edges are now the quartiles of everyone's held-out scores, computed without the
>    labels, so each band holds about a quarter of the people. With fixed quarter-width bands,
>    MRI scores bunched above 0.5 and left 16 people in the bottom band, whose strength came
>    out noisy and out of order.
> 2. The shuffled-label check now averages 200 shuffles and gives a pass or CHECK verdict.
>    A single shuffle was too noisy (one band showed x0.65 with no leak).


> **Changes in v1.1 (1 Jan 2027, found while building the MRI tables):**
> 1. The 95% range now uses the standard log method for likelihood ratios, not a bootstrap.
>    The bootstrap gave falsely narrow ranges when a band held no people of one group.
> 2. A module with sub-models (MRI: paired, T1-only, DTI-only) builds one table per sub-model.
> 3. Repeated cross-validation: a person's score is their mean held-out score over the repeats.
> 4. The app runs the final model; the table comes from the fold copies of the same pipeline.
>    Both must come from one run of the same code and settings.
> 5. Build only from runs whose controls passed, and check the counts against the run.

**Who this is for:** every module owner (MRI, voice, finger tapping, walking) and any coding
agent working on their module. Follow it exactly, so every module plugs into the app the same
way. Decided 1 January 2027; background in [[Fusion-Decision-and-Plan-2027-01]].

**What each module hands over:**
1. A **score** for every recording, on one common scale (Part A).
2. One **strength table**, built from held-out test people with the common rules (Part B),
   saved as `strength_table.json` (Part D).

The app does the rest: it looks up the band the score falls in, takes that band's strength,
and multiplies the strengths together with a starting chance. Modules never combine with each
other and never import each other's code.

All CLAUDE.md section 3 rules still apply: no UPDRS, Hoehn and Yahr, medication, clinician
ratings, DaTscan or QSM as inputs; subject-wise splits; everything learned from data fitted
inside the training fold.

---

## Part A: The score

Every module returns, per recording:

| Field | Type | Rule |
|---|---|---|
| `module` | `"mri"`, `"voice"`, `"tapping"` or `"gait"` | fixed |
| `usable` | bool | `false` if the input is too poor to score |
| `score` | float from 0 to 1, or `null` | **higher = more Parkinson's-like**. `null` when `usable` is `false` |
| `reason` | string or `null` | plain words, required when `usable` is `false` (e.g. "video too dark") |
| `model_version` | string | must match the `model_version` in the strength table; the app refuses a score whose version differs from its table's. Include the training run, e.g. MRI uses `mri-<feature set>-<sub-model>-<run>` (`mri-fs3-paired-20261230_002742`) |

Rules for the score:
- It does **not** have to be a probability. It only has to be on 0 to 1 and go up as the
  recording looks more like Parkinson's.
- The same recipe must be used when building the strength table and in the app.
- Write the recipe in one sentence in `score_definition` (Part D).
- Keep your existing explanation fields (top reasons in plain words). They are shown one click
  below the combined result.

How each module maps its current output to 0 to 1:

| Module | Current output | Score recipe |
|---|---|---|
| MRI | raw log-odds (0 = dividing line) | `score = 1 / (1 + exp(-log_odds))` |
| Voice | `risk_score` 0 to 1 | use `risk_score` as it is |
| Finger tapping | model score 0 to 1 | use it as it is |
| Walking | level 0, 1 or 2-3 with a score per level | owner defines one number that rises with severity, e.g. `p(level 1) + p(level 2-3)`. See Part C |

## Part B: Rules for building the strength table

Use these rules exactly. Do not change them per module.

1. **Held-out people only.** Use out-of-fold predictions from subject-wise cross-validation, so
   each person is scored by a model copy that never saw them. Never use training-set scores.
   Build only from a run whose leakage controls passed (CLAUDE.md 3.2), and check that the
   PD and healthy counts match that run's report.
2. **One score per person.** If a person has several recordings, use the mean of their scores.
   With repeated cross-validation, use the mean of their held-out scores over the repeats.
3. **Both groups.** Only people labelled Parkinson's (PD) or healthy control (HC). Leave out
   prodromal, SWEDD and other groups. Labels are targets only, never inputs.
4. **Four quartile bands.** Put the inner edges at the 25th, 50th and 75th percentiles of all
   the held-out scores (PD and healthy together, labels never used); the outer edges are 0
   and 1. Round the edges to 4 decimals and use them exactly as stored. Each module's table
   carries its own edges. Tied scores may merge edges; that is fine.
5. **Minimum size.** Each band needs at least 10 people in total (PD and HC together). If a
   band has fewer, merge it with the neighbouring band that has fewer people, and repeat until
   every band passes. Record every merge in `merge_notes`. (A band may hold very few people of
   one group; that is what a good test looks like. The correction in rule 6 and the range in
   rule 7 handle it.)
5b. **Strengths must rise with the score.** After rule 5, if any band's strength is lower
   than the band below it, merge the two and recompute. Repeat until the strengths rise from
   the lowest band to the highest. Record every merge in `merge_notes`. A higher score must
   never mean weaker evidence for the doctor.
6. **Strength** of a band = (PD people in band / all PD people) divided by
   (HC people in band / all HC people). Before dividing, add 0.5 to both counts in every band
   (standard correction, so a band with zero people never gives an infinite strength).
7. **Range for every strength.** 95% range by the standard log method for a likelihood ratio
   (Simel, Samsa and Matchar 1991), on the corrected counts from rule 6:
   `se = sqrt(1/a - 1/A + 1/c - 1/C)`, range = `exp(ln(strength) +/- 1.96 * se)`, where `a` and
   `c` are the corrected PD and healthy counts in the band and `A` and `C` the corrected totals.
   Do not bootstrap: when a band holds no people of one group, every resample holds none too,
   and the range comes out falsely narrow.
8. **Sanity check.** Shuffle the PD/HC labels 200 times (seed 20270101), rebuild the
   strengths each time on the same bands, and average. Every averaged strength must fall
   between 0.8 and 1.25 ("pass"); otherwise the verdict is "CHECK": stop and look for a leak.
9. **No tuning after looking.** Do not retrain the model, change the bands or drop people after
   seeing the table. If something must change, bump `model_version` and rebuild.
10. **Reproducible.** The table is made by a script in your module (e.g.
    `models/<module>/src/build_strength_table.py`). No hand-made numbers.
11. **Same pipeline as the app.** The app scores new people with the final model; the table
    comes from the cross-validation fold copies. Both must come from one run of the same code,
    features and settings. Put that run's name in `model_version`, and rebuild the table
    whenever the model the app runs changes.
12. **One table per sub-model.** If your module picks between models depending on what input
    is available (MRI: T1 + DTI, T1 only, DTI only), build one table for each, from that
    sub-model's own held-out scores, and record it in `sub_model`.

## Part C: Walking is a special case

The current gait model grades walking severity and was trained only on people who already have
Parkinson's, so its own test data has no healthy walkers. Rule 3 cannot be met from that data
alone. Two ways, to agree between Fernando and Yasindu:

1. Build the table from a dataset that has both PD and healthy walkers, scored by the same model.
2. Two-step route: (a) Fernando's cross-validated table of predicted level against true level;
   (b) PPMI counts of the same MDS-UPDRS walking item for PD and healthy people (printed as
   counts only by a script; PPMI data agreement). Combine them into a strength per level.

Route 2 now has a script: `scripts/count_ppmi_gait_item.py` (baseline visit, one row per
person, ON-state ratings left out, blank item = missing, levels 2-4 pooled as "2-3", small
levels merged). It prints counts only and writes a table. Without Fernando's held-out
confusion matrix (`--confusion`, JSON `{"matrix": 3x3}`, rows = clinician level, each row
summing to 1) the table is marked `"usable_in_app": false`, because the app's level is often
wrong and the clinician-level strengths would overstate it. With it, the table holds
`app_level_strengths`, with one stated assumption: the model errs the same way on healthy
walkers as on PD walkers (never measured, as it saw no healthy walkers).

Until a usable table exists, walking is shown beside the result and does not change the chance.

## Part D: File format

Save to `models/<module>/artifacts/strength_table.json` (one file per sub-model where rule 12
applies, e.g. MRI writes `models/mri/artifacts/strength_tables/strength_table_paired.json`).
The `artifacts/` folders are git-ignored, like model bundles: share the table with the team
privately, together with the bundle it belongs to, not through git.

```json
{
  "contract_version": "1.3",
  "module": "voice",
  "sub_model": null,
  "model_version": "voice-1.3",
  "score_definition": "risk_score from the calibrated L1 model, unchanged",
  "built_on": {
    "dataset": "name of the dataset",
    "n_pd": 0,
    "n_hc": 0,
    "cv": "subject-wise, 5 folds x 10 repeats, out-of-fold mean per person"
  },
  "bands": [
    {"low": 0.0,    "high": 0.4127, "n_pd": 0, "n_hc": 0, "strength": 0.0, "ci_low": 0.0, "ci_high": 0.0},
    {"low": 0.4127, "high": 0.5903, "n_pd": 0, "n_hc": 0, "strength": 0.0, "ci_low": 0.0, "ci_high": 0.0},
    {"low": 0.5903, "high": 0.7411, "n_pd": 0, "n_hc": 0, "strength": 0.0, "ci_low": 0.0, "ci_high": 0.0},
    {"low": 0.7411, "high": 1.0,    "n_pd": 0, "n_hc": 0, "strength": 0.0, "ci_low": 0.0, "ci_high": 0.0}
  ],
  "band_rule": "quartiles of all held-out scores, computed without the labels",
  "merge_notes": [],
  "shuffled_label_strengths": [1.0, 1.0, 1.0, 1.0],
  "shuffle_check": "pass: all 4 averaged strengths within 0.8-1.25",
  "shuffles": 200,
  "interval_method": "95% range, log method for a likelihood ratio (Simel et al. 1991)",
  "shuffle_seed": 20270101,
  "code_commit": "git short hash",
  "created": "YYYY-MM-DD"
}
```

The numbers above are placeholders only. The last band's `high` includes 1.0.
No subject IDs or any person-level data go in this file.

## Part E: Reference code

Use this tested file, `models/mri/src/strength_table.py` (23 tests in `models/mri/tests/test_strength_table.py`), or code that gives identical results. Call `build(scores, is_pd)` with one held-out score per person. MRI's own builder, `build_mri_strength_tables.py`, shows how to read a training run, check it and write the JSON.

```python
"""Strength tables: turn a module's held-out scores into evidence the fusion rule can multiply.

Implements docs/fusion/score-and-strength-table-contract.md (contract v1.3), Part B and Part E.
A strength table splits the 0-1 score into fixed bands. For each band:

    strength = (share of PD people in the band) / (share of healthy people in the band)

so a score in a band with strength 4 is four times as common in people with Parkinson's as in
healthy people. Built only from out-of-fold (held-out) scores, one per person, with a 95% range
for every strength and a shuffled-label check that every strength falls near 1.

Bands (contract v1.2): the edges are the quartiles of everyone's held-out scores, computed
without looking at who has Parkinson's, so each band holds about a quarter of the people.
Fixed quarter-width bands (0-0.25, ...) were tried first: MRI scores bunch above 0.5, which
left 16 people in the bottom band and gave a noisy, out-of-order strength there.

Order (contract v1.3): a higher score must never mean weaker evidence. If a band's strength is
lower than the band below it, the two are merged (pool adjacent violators) and the strengths
recomputed, until they rise. Found on the first real MRI tables: two middle bands came out
x1.17 then x1.00, with ranges that overlapped almost completely.

The range is the standard log method for a likelihood ratio (Simel, Samsa and Matchar 1991),
on the corrected counts. A bootstrap was tried first and rejected: when a band holds no healthy
people, every resample also holds none, so the bootstrap range came out falsely narrow.

Nothing here is MRI-specific; it lives in models/mri until the team agrees to move it to
models/common (a shared path, CODEOWNERS review).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

CONTRACT_VERSION = "1.3"  # must match docs/fusion/score-and-strength-table-contract.md
EDGES: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
)  # fixed widths; tests and comparisons only
N_BANDS = 4  # quartile bands (contract rule 4)
EDGE_DECIMALS = 4  # edges are rounded, then used exactly as stored
MIN_PER_BAND = 10  # people in a band, PD and healthy together (contract rule 5)
CORRECTION = 0.5  # added to every band count before dividing (contract rule 6)
Z95 = 1.959964  # 95% range (contract rule 7)
SEED = 20270101  # for the shuffled-label check (contract rule 8)
SHUFFLES = 200  # shuffles averaged in the check (contract rule 8)
SHUFFLE_OK = (0.8, 1.25)  # every averaged shuffled strength must fall in this range
QUARTILE_RULE = "quartiles of all held-out scores, computed without the labels"


class StrengthTableError(ValueError):
    """The input breaks a contract rule; the table must not be built."""


@dataclass
class Band:
    low: float
    high: float
    n_pd: int
    n_hc: int
    strength: float
    ci_low: float
    ci_high: float


@dataclass
class StrengthTable:
    bands: list[Band]
    merge_notes: list[str] = field(default_factory=list)
    shuffled_label_strengths: list[float] = field(default_factory=list)
    shuffle_check: str = ""
    band_rule: str = ""
    n_pd: int = 0
    n_hc: int = 0

    def to_dict(self) -> dict:
        return {
            "bands": [asdict(b) for b in self.bands],
            "merge_notes": list(self.merge_notes),
            "shuffled_label_strengths": list(self.shuffled_label_strengths),
            "shuffle_check": self.shuffle_check,
            "band_rule": self.band_rule,
        }

    def lookup(self, score: float) -> Band:
        """The band a score falls in (the last band includes 1.0)."""
        if not 0.0 <= score <= 1.0:
            raise StrengthTableError(f"score {score} is outside 0 to 1")
        for b in self.bands[:-1]:
            if b.low <= score < b.high:
                return b
        return self.bands[-1]


def band_index(scores: np.ndarray, edges: list[float] | tuple[float, ...]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges), scores, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)  # a score of exactly 1.0 goes in the last band


def strengths(
    scores: np.ndarray, is_pd: np.ndarray, edges: list[float] | tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = band_index(scores, edges)
    k = len(edges) - 1
    n_pd = np.bincount(b[is_pd], minlength=k)
    n_hc = np.bincount(b[~is_pd], minlength=k)
    share_pd = (n_pd + CORRECTION) / (n_pd.sum() + CORRECTION * k)
    share_hc = (n_hc + CORRECTION) / (n_hc.sum() + CORRECTION * k)
    return n_pd, n_hc, share_pd / share_hc


def ranges(n_pd: np.ndarray, n_hc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95% range of each strength: log method on the corrected counts (Simel et al. 1991)."""
    k = len(n_pd)
    a, c = n_pd + CORRECTION, n_hc + CORRECTION
    tot_a, tot_c = n_pd.sum() + CORRECTION * k, n_hc.sum() + CORRECTION * k
    log_s = np.log((a / tot_a) / (c / tot_c))
    se = np.sqrt(1 / a - 1 / tot_a + 1 / c - 1 / tot_c)
    return np.exp(log_s - Z95 * se), np.exp(log_s + Z95 * se)


def quartile_edges(scores: np.ndarray, n_bands: int = N_BANDS) -> tuple[float, ...]:
    """Band edges at the quantiles of all scores (labels are never used). Ties may merge edges."""
    inner = np.quantile(scores, np.linspace(0, 1, n_bands + 1)[1:-1])
    inner = [round(float(q), EDGE_DECIMALS) for q in inner]
    kept = sorted({q for q in inner if 0.0 < q < 1.0})
    return (0.0, *kept, 1.0)


def shuffle_check(
    scores: np.ndarray,
    labels: np.ndarray,
    edges,
    seed: int = SEED,
    shuffles: int = SHUFFLES,
) -> tuple[np.ndarray, str]:
    """Average strength per band over many label shuffles; every one should be near 1."""
    rng = np.random.default_rng(seed)
    runs = np.array([strengths(scores, rng.permutation(labels), edges)[2] for _ in range(shuffles)])
    mean = runs.mean(axis=0)
    ok = bool(((mean >= SHUFFLE_OK[0]) & (mean <= SHUFFLE_OK[1])).all())
    verdict = (
        f"pass: all {len(mean)} averaged strengths within {SHUFFLE_OK[0]}-{SHUFFLE_OK[1]}"
        if ok
        else f"CHECK: an averaged shuffled strength is outside {SHUFFLE_OK[0]}-{SHUFFLE_OK[1]}; "
        "look for leakage before using this table"
    )
    return mean, verdict


def merge_small_bands(
    scores: np.ndarray, is_pd: np.ndarray, edges: tuple[float, ...]
) -> tuple[list[float], list[str]]:
    """Merge any band with fewer than MIN_PER_BAND people into its smaller neighbour."""
    edges_l, notes = list(edges), []
    while len(edges_l) > 2:
        n_pd, n_hc, _ = strengths(scores, is_pd, edges_l)
        total = n_pd + n_hc
        small = [i for i in range(len(total)) if total[i] < MIN_PER_BAND]
        if not small:
            break
        i = small[0]
        left = i - 1 if i > 0 else None
        right = i + 1 if i < len(total) - 1 else None
        j = left if right is None or left is not None and total[left] <= total[right] else right
        cut = edges_l[max(i, j)]  # the edge between band i and its neighbour j
        notes.append(
            f"band {edges_l[i]:.2f}-{edges_l[i + 1]:.2f} had {int(total[i])} people; "
            f"merged with its neighbour (edge {cut:.2f} removed)"
        )
        edges_l.remove(cut)
    return edges_l, notes


def merge_out_of_order(
    scores: np.ndarray, is_pd: np.ndarray, edges: list[float]
) -> tuple[list[float], list[str]]:
    """Merge adjacent bands whose strengths fall as the score rises (pool adjacent violators)."""
    edges_l, notes = list(edges), []
    while len(edges_l) > 2:
        _, _, s = strengths(scores, is_pd, edges_l)
        drops = [i for i in range(len(s) - 1) if s[i + 1] < s[i]]
        if not drops:
            break
        i = drops[0]
        cut = edges_l[i + 1]
        notes.append(
            f"bands {edges_l[i]:.4g}-{cut:.4g} (x{s[i]:.2f}) and {cut:.4g}-{edges_l[i + 2]:.4g} "
            f"(x{s[i + 1]:.2f}) were out of order; merged (edge {cut:.4g} removed)"
        )
        edges_l.remove(cut)
    return edges_l, notes


def check_inputs(scores: np.ndarray, is_pd: np.ndarray) -> None:
    if scores.shape != is_pd.shape or scores.ndim != 1:
        raise StrengthTableError("scores and labels must be two lists of the same length")
    if np.isnan(scores).any():
        raise StrengthTableError("some people have no score; every person needs one held-out score")
    if (scores < 0).any() or (scores > 1).any():
        raise StrengthTableError("scores must be on 0 to 1 (contract Part A)")
    if is_pd.sum() == 0 or (~is_pd).sum() == 0:
        raise StrengthTableError("both groups are needed: people with PD and healthy people")


def build(
    scores,
    is_pd,
    edges: tuple[float, ...] | None = None,
    seed: int = SEED,
) -> StrengthTable:
    """scores: one held-out score per person (0-1). is_pd: True for PD, False for healthy.

    edges: None (the contract rule) puts the edges at the quartiles of all scores; pass fixed
    edges only for tests or comparisons.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(is_pd)
    if labels.dtype != bool:
        if not set(np.unique(labels).tolist()) <= {0, 1}:
            raise StrengthTableError("labels must be PD (1) or healthy control (0) only")
        labels = labels.astype(bool)
    check_inputs(scores, labels)
    rule = (
        "fixed edges " + ", ".join(f"{e:g}" for e in edges) if edges is not None else QUARTILE_RULE
    )
    start = quartile_edges(scores) if edges is None else tuple(edges)
    used, notes = merge_small_bands(scores, labels, start)
    used, order_notes = merge_out_of_order(scores, labels, used)
    notes += order_notes
    n_pd, n_hc, s = strengths(scores, labels, used)
    lo, hi = ranges(n_pd, n_hc)
    shuffled, verdict = shuffle_check(scores, labels, used, seed)
    bands = [
        Band(
            low=float(used[k]),
            high=float(used[k + 1]),
            n_pd=int(n_pd[k]),
            n_hc=int(n_hc[k]),
            strength=float(s[k]),
            ci_low=float(lo[k]),
            ci_high=float(hi[k]),
        )
        for k in range(len(used) - 1)
    ]
    return StrengthTable(
        bands=bands,
        merge_notes=notes,
        shuffled_label_strengths=[float(x) for x in shuffled],
        shuffle_check=verdict,
        band_rule=rule,
        n_pd=int(labels.sum()),
        n_hc=int((~labels).sum()),
    )
```

Add tests for it, including cases that must fail: training-set scores passed in, a band below
the minimum left unmerged, labels that are not PD/HC.

## Part F: Handover checklist

- [ ] Score follows Part A; `usable: false` with a reason on poor input
- [ ] `strength_table.json` built by a script, following every rule in Part B
- [ ] Shuffle check says "pass"
- [ ] Strengths rise from the lowest band to the highest (rule 5b)
- [ ] `model_version` in the table matches the model the app runs
- [ ] No person-level data or IDs in the table or in logs
- [ ] A short `strength_table.md` next to it: the score recipe, dataset, counts and any merges

## How the app uses it (for reference)

1. Start from the clinic's Parkinson's rate, adjusted for age.
2. For each usable test: find the band its score falls in, multiply the odds by that band's
   strength. Skip missing or unusable tests; never count them as normal.
3. The final chance, with a range from the strength ranges, falls into one of three results:
   no referral needed, retest in 2 to 3 months, or refer to a specialist. A second range shows
   where the chance could land if the missing tests were done; it widens with every missing
   test (CLAUDE.md 3.5). Until the two lines are agreed with the supervisors and a
   neurologist, the app shows the chance and says the lines are not set yet.
4. The screen shows each test's strength as its contribution, plus the module's own reasons.
5. Very large strengths from very small counts come with very wide ranges. Whether the app
   caps them is a team decision, still open.

## Related
- [[Fusion-Decision-and-Plan-2027-01]] · [[Modality-Contract]] · [[Modality-Pairing-Problem]]
- In the repo: `models/fusion/src/evidence_rule.py` (the combining rule), `models/mri/src/build_mri_strength_tables.py` (a worked builder)
