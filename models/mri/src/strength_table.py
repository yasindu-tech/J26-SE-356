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
