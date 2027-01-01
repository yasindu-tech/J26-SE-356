"""Combine the four tests into one screening result by multiplying the evidence.

Decided 1 January 2027 (vault: Fusion-Decision-and-Plan-2027-01). There is no trained fusion
model: nobody in our data did all four tests. Instead:

1. Start from the starting chance: how common Parkinson's is for people like this patient at
   this clinic.
2. For each usable test, find the band its 0-1 score falls in, in that module's strength table
   (docs/fusion/score-and-strength-table-contract.md), and multiply the odds by the band's
   strength.
3. Tests that are missing or not usable are skipped. They are never counted as normal.

Two ranges are reported, because they answer different questions:

* ``range_95``: how sure we are of the result, given the tests that were done (it comes from
  the uncertainty in each strength). It does NOT grow when tests are missing; with fewer tests
  it is often narrower, because fewer uncertain strengths are multiplied.
* ``range_if_missing_done``: where the result could land if the missing tests were done. For
  each missing test that has a table, the simulation draws whether the patient has Parkinson's
  (from the current chance) and then a band, using how often each band occurs in people with
  and without Parkinson's in that table. This range widens with every missing test, which is
  what CLAUDE.md 3.5 asks for, and it is the one used to say "capture another test".
4. The final chance falls below, between or above two lines: no referral needed, retest in 2 to
   3 months, or refer to a specialist. The line values are set with the supervisors and a
   neurologist; this code refuses to decide until they are given.

The explanation is exact: each test's contribution is its strength, and the starting odds times
all the strengths equal the final odds. Nothing is estimated after the fact.

The rule assumes the tests do not repeat each other's evidence. That assumption is checked on
paired data (mPower, PPMI subsets) before results are claimed.

This module reads strength tables as JSON only; it never imports a modality's code.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

RULE_VERSION = "evidence-rule-1"
SUPPORTED_CONTRACTS = {"1.3"}
MODULES = ("mri", "voice", "tapping", "gait")
Z95 = 1.959964
DRAWS = 20000
SEED = 20270101

DECISIONS = {
    "no_referral": "No referral needed",
    "retest": "Retest in 2 to 3 months",
    "refer": "Refer to a specialist",
}


class EvidenceRuleError(ValueError):
    """The inputs break a rule; no result may be given."""


@dataclass
class ModuleResult:
    """One module's output for this patient (contract Part A)."""

    module: str
    usable: bool
    score: float | None = None
    reason: str | None = None
    model_version: str | None = None
    sub_model: str | None = None


@dataclass
class Contribution:
    module: str
    sub_model: str | None
    score: float
    band: str
    strength: float
    strength_low: float
    strength_high: float
    direction: str  # "towards Parkinson's", "away from Parkinson's" or "no information"


@dataclass
class Skipped:
    module: str
    reason: str


@dataclass
class Result:
    rule_version: str
    starting_chance: float
    final_chance: float | None
    range_95: list[float] | None
    decision: str | None
    decision_text: str
    contributions: list[Contribution] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)
    range_if_missing_done: list[float] | None = None
    range_crosses_a_line: bool = False
    suggest_next: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ strength tables


@dataclass
class Table:
    module: str
    sub_model: str | None
    model_version: str
    bands: list[dict]

    def lookup(self, score: float) -> dict:
        if not 0.0 <= score <= 1.0:
            raise EvidenceRuleError(f"{self.module}: score {score} is outside 0 to 1")
        for b in self.bands[:-1]:
            if b["low"] <= score < b["high"]:
                return b
        return self.bands[-1]


def load_table(path: Path | str) -> Table:
    d = json.loads(Path(path).read_text())
    if str(d.get("contract_version")) not in SUPPORTED_CONTRACTS:
        raise EvidenceRuleError(
            f"{path}: contract version {d.get('contract_version')} is not supported "
            f"({', '.join(sorted(SUPPORTED_CONTRACTS))}); rebuild the table"
        )
    if d.get("module") not in MODULES:
        raise EvidenceRuleError(f"{path}: unknown module {d.get('module')!r}")
    check = str(d.get("shuffle_check", ""))
    if not check.startswith("pass"):
        raise EvidenceRuleError(f"{path}: the table's shuffle check did not pass ({check!r})")
    bands = sorted(d["bands"], key=lambda b: b["low"])
    if bands[0]["low"] != 0.0 or bands[-1]["high"] != 1.0:
        raise EvidenceRuleError(f"{path}: bands must cover 0 to 1")
    for a, b in zip(bands, bands[1:], strict=False):
        if a["high"] != b["low"]:
            raise EvidenceRuleError(f"{path}: bands have a gap or overlap at {a['high']}")
        if b["strength"] < a["strength"]:
            raise EvidenceRuleError(f"{path}: strengths do not rise with the score (rule 5b)")
    return Table(d["module"], d.get("sub_model"), d["model_version"], bands)


def load_tables(paths) -> dict[tuple[str, str | None], Table]:
    tables: dict[tuple[str, str | None], Table] = {}
    for p in paths:
        t = load_table(p)
        key = (t.module, t.sub_model)
        if key in tables:
            raise EvidenceRuleError(f"two tables for {t.module} {t.sub_model or ''}".strip())
        tables[key] = t
    return tables


# ------------------------------------------------------------------ the rule


def _odds(p: float) -> float:
    return p / (1 - p)


def _chance(odds: float) -> float:
    return odds / (1 + odds)


def _band_shares(table: Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ln(strength), share of PD people and share of healthy people in each band."""
    k = len(table.bands)
    n_pd = np.array([b["n_pd"] for b in table.bands], float) + 0.5
    n_hc = np.array([b["n_hc"] for b in table.bands], float) + 0.5
    if n_pd.sum() <= 0.5 * k or n_hc.sum() <= 0.5 * k:
        raise EvidenceRuleError(f"{table.module}: the table has no counts for one group")
    log_s = np.log([b["strength"] for b in table.bands])
    return log_s, n_pd / n_pd.sum(), n_hc / n_hc.sum()


SUB_MODEL_PREFERENCE = ("paired", None, "t1", "dti")  # table used for a module not captured


def _table_for_missing(module: str, tables: dict) -> Table | None:
    for sub in SUB_MODEL_PREFERENCE:
        if (module, sub) in tables:
            return tables[(module, sub)]
    return next((t for (m, _), t in tables.items() if m == module), None)


def _se(band: dict) -> float:
    """Spread of ln(strength), read back from the table's 95% range."""
    lo, hi = band["ci_low"], band["ci_high"]
    if not (0 < lo <= band["strength"] <= hi):
        raise EvidenceRuleError("a band's 95% range does not contain its strength")
    return (math.log(hi) - math.log(lo)) / (2 * Z95)


def _direction(band: dict) -> str:
    if band["ci_low"] > 1:
        return "towards Parkinson's"
    if band["ci_high"] < 1:
        return "away from Parkinson's"
    return "no information"  # the range includes 1


def combine(
    tests: list[ModuleResult],
    tables: dict[tuple[str, str | None], Table],
    starting_chance: float,
    lines: tuple[float, float] | None,
    draws: int = DRAWS,
    seed: int = SEED,
) -> Result:
    """One screening result from whatever tests are available.

    starting_chance: how common Parkinson's is for people like this patient at this clinic, as
    a fraction (0.02 for 2 in 100). lines: (low, high) final chances that separate the three
    results; None until the team has set them.
    """
    if not 0 < starting_chance < 1:
        raise EvidenceRuleError("the starting chance must be between 0 and 1 (e.g. 0.02)")
    if lines is not None and not 0 < lines[0] < lines[1] < 1:
        raise EvidenceRuleError("lines must be two chances with 0 < low < high < 1")
    seen = [t.module for t in tests]
    for m in seen:
        if m not in MODULES:
            raise EvidenceRuleError(f"unknown module {m!r}")
    if len(seen) != len(set(seen)):
        raise EvidenceRuleError("one result per module; combine a module's recordings first")

    used: list[Contribution] = []
    skipped: list[Skipped] = []
    log_s, ses = [], []
    for m in MODULES:
        t = next((x for x in tests if x.module == m), None)
        if t is None:
            skipped.append(Skipped(m, "not captured"))
            continue
        if not t.usable or t.score is None:
            skipped.append(Skipped(m, t.reason or "not usable"))
            continue
        table = tables.get((m, t.sub_model))
        if table is None:
            if m == "gait":
                skipped.append(Skipped(m, "no strength table yet; walking is shown beside"))
            else:
                skipped.append(Skipped(m, "no strength table for this model"))
            continue
        if t.model_version != table.model_version:
            raise EvidenceRuleError(
                f"{m}: the result came from model {t.model_version!r} but the table is for "
                f"{table.model_version!r}; rebuild the table for the model the app runs"
            )
        band = table.lookup(float(t.score))
        c = Contribution(
            module=m,
            sub_model=t.sub_model,
            score=float(t.score),
            band=f"{band['low']:.4g}-{band['high']:.4g}",
            strength=float(band["strength"]),
            strength_low=float(band["ci_low"]),
            strength_high=float(band["ci_high"]),
            direction=_direction(band),
        )
        used.append(c)
        log_s.append(math.log(band["strength"]))
        ses.append(_se(band))

    if not used:
        return Result(
            rule_version=RULE_VERSION,
            starting_chance=starting_chance,
            final_chance=None,
            range_95=None,
            decision=None,
            decision_text="No result: no usable test with a strength table",
            contributions=used,
            skipped=skipped,
            notes=["Capture at least one test. A missing test is never counted as normal."],
        )

    start_log_odds = math.log(_odds(starting_chance))
    final = _chance(math.exp(start_log_odds + sum(log_s)))
    rng = np.random.default_rng(seed)
    sims = start_log_odds + rng.normal(np.array(log_s), np.array(ses), size=(draws, len(used))).sum(
        axis=1
    )
    lo, hi = (float(x) for x in 1 / (1 + np.exp(-np.percentile(sims, [2.5, 97.5]))))

    # where the result could land if the missing tests were done
    could = sims.copy()
    missing_tables = [
        tb
        for sk in skipped
        if sk.reason == "not captured" and (tb := _table_for_missing(sk.module, tables)) is not None
    ]
    if missing_tables:
        has_pd = rng.random(draws) < 1 / (1 + np.exp(-sims))
        for tb in missing_tables:
            log_b, share_pd, share_hc = _band_shares(tb)
            band_pd = rng.choice(len(log_b), size=draws, p=share_pd)
            band_hc = rng.choice(len(log_b), size=draws, p=share_hc)
            could += log_b[np.where(has_pd, band_pd, band_hc)]
    c_lo, c_hi = (float(x) for x in 1 / (1 + np.exp(-np.percentile(could, [2.5, 97.5]))))

    notes = []
    if len(used) == 1:
        notes.append("Based on a single test: wide uncertainty.")
    decision, crosses, suggest = None, False, []
    if lines is None:
        text = "Referral lines not set yet"
    else:
        low, high = lines
        decision = "no_referral" if final < low else "refer" if final >= high else "retest"
        crosses = any(c_lo < x < c_hi for x in lines)
        text = DECISIONS[decision]
        if decision == "retest" or crosses:
            suggest = [
                s.module for s in skipped if s.reason == "not captured" and s.module != "gait"
            ]
            if suggest:
                notes.append(
                    "Capturing a missing test now could settle this: " + ", ".join(suggest) + "."
                )
    return Result(
        rule_version=RULE_VERSION,
        starting_chance=starting_chance,
        final_chance=final,
        range_95=[lo, hi],
        range_if_missing_done=[c_lo, c_hi],
        decision=decision,
        decision_text=text,
        contributions=used,
        skipped=skipped,
        range_crosses_a_line=crosses,
        suggest_next=suggest,
        notes=notes,
    )
