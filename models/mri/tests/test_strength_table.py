"""Tests for strength_table.py and build_mri_strength_tables.py (contract v1).

Synthetic data only. Each rule that protects the numbers has a test that proves it fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import build_mri_strength_tables as mri
import numpy as np
import pandas as pd
import pytest
import strength_table as st


def _people(n_pd=300, n_hc=150, seed=0, a=(4, 2), b=(2, 4)):
    rng = np.random.default_rng(seed)
    scores = np.r_[rng.beta(*a, n_pd), rng.beta(*b, n_hc)]
    return scores, np.r_[np.ones(n_pd, bool), np.zeros(n_hc, bool)]


def test_strength_is_share_in_pd_over_share_in_healthy() -> None:
    # 20 PD and 20 healthy per band at known places: every band 50/50 except the last
    scores = np.r_[
        [0.1] * 10,
        [0.3] * 10,
        [0.6] * 10,
        [0.9] * 30,  # PD: 10, 10, 10, 30
        [0.1] * 30,
        [0.3] * 10,
        [0.6] * 10,
        [0.9] * 10,
    ]  # HC: 30, 10, 10, 10
    is_pd = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    t = st.build(scores, is_pd, edges=st.EDGES)
    s = [b.strength for b in t.bands]
    k = 4
    expect = [
        ((p + 0.5) / (60 + 0.5 * k)) / ((h + 0.5) / (60 + 0.5 * k))
        for p, h in [(10, 30), (10, 10), (10, 10), (30, 10)]
    ]
    assert s == pytest.approx(expect)
    assert [b.n_pd for b in t.bands] == [10, 10, 10, 30]
    assert t.merge_notes == []


def test_empty_band_gets_a_wide_range_not_a_falsely_narrow_one() -> None:
    # found while building MRI: 43 PD and 0 healthy in the top band gave a bootstrap range of
    # 37 to 54. With no healthy people there, the honest range must be wide.
    scores = np.r_[[0.1] * 20, [0.9] * 20, [0.1] * 40]
    is_pd = np.r_[np.ones(40, bool), np.zeros(40, bool)]
    t = st.build(scores, is_pd, edges=st.EDGES)
    top = t.bands[-1]
    assert top.n_hc == 0
    assert top.ci_high / top.ci_low > 50


def test_out_of_order_bands_are_merged_until_strengths_rise() -> None:
    # found on the real MRI paired table: x0.45, x1.17, x1.00, x2.38
    scores = np.r_[
        [0.1] * 57,
        [0.3] * 84,
        [0.6] * 80,
        [0.9] * 99,  # PD
        [0.1] * 62,
        [0.3] * 35,
        [0.6] * 39,
        [0.9] * 20,
    ]  # healthy
    is_pd = np.r_[np.ones(320, bool), np.zeros(156, bool)]
    t = st.build(scores, is_pd, edges=st.EDGES)
    s = [b.strength for b in t.bands]
    assert len(t.bands) == 3
    assert s == sorted(s)
    assert [b.n_pd for b in t.bands] == [57, 164, 99]
    assert any("out of order" in n for n in t.merge_notes)


def test_bands_already_in_order_are_left_alone() -> None:
    scores = np.r_[
        [0.1] * 10,
        [0.3] * 20,
        [0.6] * 30,
        [0.9] * 40,
        [0.1] * 40,
        [0.3] * 30,
        [0.6] * 20,
        [0.9] * 10,
    ]
    is_pd = np.r_[np.ones(100, bool), np.zeros(100, bool)]
    t = st.build(scores, is_pd, edges=st.EDGES)
    assert len(t.bands) == 4 and t.merge_notes == []


def test_a_good_test_gives_rising_strengths_with_ranges() -> None:
    scores, is_pd = _people()
    t = st.build(scores, is_pd)
    s = [b.strength for b in t.bands]
    assert s == sorted(s)  # higher score, stronger evidence
    assert s[0] < 1 < s[-1]
    for b in t.bands:
        assert b.ci_low <= b.strength <= b.ci_high


def test_shuffled_labels_give_strengths_near_one() -> None:
    scores, is_pd = _people(n_pd=320, n_hc=156)
    t = st.build(scores, is_pd)
    assert all(0.85 < x < 1.15 for x in t.shuffled_label_strengths)
    assert t.shuffle_check.startswith("pass")


def test_quartile_bands_are_even_and_ignore_the_labels() -> None:
    # found while building MRI: scores bunched above 0.5 left 16 people in a fixed-width band
    scores, is_pd = _people(n_pd=320, n_hc=156, a=(5, 2), b=(3, 2))
    edges = st.quartile_edges(scores)
    sizes = np.bincount(st.band_index(scores, edges))
    assert len(edges) == 5 and sizes.max() - sizes.min() <= 4
    assert edges[0] == 0.0 and edges[-1] == 1.0
    # the starting edges come from the scores alone: shuffling labels cannot move them
    rng = np.random.default_rng(1)
    assert st.quartile_edges(scores[rng.permutation(len(scores))]) == edges
    assert st.build(scores, is_pd).band_rule == st.QUARTILE_RULE


def test_edges_are_stored_rounded_and_used_exactly() -> None:
    scores, is_pd = _people()
    t = st.build(scores, is_pd)
    for b in t.bands:
        assert round(b.low, st.EDGE_DECIMALS) == b.low
    # every person is counted in the band that lookup() would give them
    counted = {id(b): 0 for b in t.bands}
    for x in scores:
        counted[id(t.lookup(float(x)))] += 1
    assert [counted[id(b)] for b in t.bands] == [b.n_pd + b.n_hc for b in t.bands]


def test_identical_scores_collapse_to_one_band() -> None:
    t = st.build(np.full(40, 0.6), np.r_[np.ones(20, bool), np.zeros(20, bool)])
    assert len(t.bands) == 1 and t.bands[0].strength == pytest.approx(1.0)


def test_shuffle_check_flags_strengths_away_from_one(monkeypatch) -> None:
    monkeypatch.setattr(st, "SHUFFLE_OK", (0.999, 1.001))  # no real table is this tight
    scores, is_pd = _people(n_pd=60, n_hc=30)
    _, verdict = st.shuffle_check(scores, is_pd, st.quartile_edges(scores), shuffles=20)
    assert verdict.startswith("CHECK")


def test_small_band_is_merged_and_recorded() -> None:
    scores, is_pd = _people(n_pd=60, n_hc=60, a=(8, 1), b=(1, 8))
    scores = np.where((scores > 0.25) & (scores < 0.5), 0.2, scores)  # empty the 0.25-0.5 band
    t = st.build(scores, is_pd, edges=st.EDGES)
    assert len(t.bands) < 4 and t.merge_notes
    assert all(b.n_pd + b.n_hc >= st.MIN_PER_BAND for b in t.bands)


def test_a_very_good_test_keeps_its_bands() -> None:
    # near-perfect separation must not collapse into one band (found while building MRI)
    scores, is_pd = _people(n_pd=40, n_hc=40, a=(8, 1), b=(1, 8))
    t = st.build(scores, is_pd)
    assert len(t.bands) >= 2
    assert t.bands[-1].strength > 5
    assert t.bands[0].strength < 0.2


def test_score_of_exactly_one_is_in_the_last_band() -> None:
    assert st.band_index(np.array([0.0, 0.25, 0.999, 1.0]), st.EDGES).tolist() == [
        0,
        1,
        3,
        3,
    ]
    scores, is_pd = _people()
    t = st.build(scores, is_pd)
    assert t.lookup(1.0) is t.bands[-1]
    with pytest.raises(st.StrengthTableError):
        t.lookup(1.2)


@pytest.mark.parametrize(
    "scores, labels, why",
    [
        ([0.2, 1.3], [1, 0], "must be on 0 to 1"),
        ([0.2, np.nan], [1, 0], "no score"),
        ([0.2, 0.4], [1, 1], "both groups"),
        ([0.2, 0.4], [1, 2], r"PD \(1\) or healthy"),
    ],
)
def test_bad_inputs_are_refused(scores, labels, why) -> None:
    with pytest.raises(st.StrengthTableError, match=why):
        st.build(scores, labels)


# ------------------------------------------------------------------ MRI builder


def _fake_run(tmp: Path, name="20990101_000000", harmonisation=None, valid=True) -> Path:
    run = tmp / name
    run.mkdir()
    scores, is_pd = _people(n_pd=120, n_hc=60)
    settings = {
        "folds": 5,
        "repeats": 10,
        "feature_sets": {"t1": "fs3", "dti": "fs3"},
        "code_dirty": False,
    }
    if harmonisation:
        settings["harmonisation"] = harmonisation
    sets = []
    for s, model in mri.SETS.items():
        pd.DataFrame(
            {
                "subject": [f"p{i}" for i in range(len(scores))],
                "y": is_pd.astype(int),
                model: scores,
            }
        ).to_csv(run / f"predictions_{s}.csv", index=False)
        sets.append({"name": s, "n": len(scores), "n_pd": int(is_pd.sum()), "valid": valid})
    (run / "results.json").write_text(json.dumps({"settings": settings, "sets": sets}))
    return run


def test_mri_builds_one_table_per_sub_model_without_ids(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    out = tmp_path / "out"
    assert mri.main(["--run", str(run), "--out", str(out)]) == 0
    for s in mri.SETS:
        t = json.loads((out / f"strength_table_{s}.json").read_text())
        assert t["module"] == "mri" and t["sub_model"] == s
        assert t["model_version"] == f"mri-fs3-{s}-{run.name}"
        assert t["built_on"]["n_pd"] == 120 and t["built_on"]["n_hc"] == 60
        text = (out / f"strength_table_{s}.json").read_text()
        assert '"p1"' not in text and '"subject"' not in text  # no person-level data
    assert "p1" not in (out / "strength_tables.md").read_text()


def test_mri_refuses_a_leaky_run(tmp_path: Path) -> None:
    run = _fake_run(tmp_path, name="20990101_000000_leak_leaky_dx", harmonisation="leaky_dx")
    assert mri.main(["--run", str(run), "--out", str(tmp_path / "o")]) == 1
    assert not (tmp_path / "o").exists()


def test_mri_refuses_a_set_that_failed_its_controls(tmp_path: Path) -> None:
    run = _fake_run(tmp_path, valid=False)
    assert mri.main(["--run", str(run), "--out", str(tmp_path / "o")]) == 1


def test_mri_refuses_counts_that_do_not_match_the_run(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    payload = json.loads((run / "results.json").read_text())
    payload["sets"][0]["n_pd"] = 999
    (run / "results.json").write_text(json.dumps(payload))
    assert mri.main(["--run", str(run), "--out", str(tmp_path / "o")]) == 1


def test_mri_refuses_duplicate_people(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    p = run / "predictions_paired.csv"
    df = pd.read_csv(p)
    pd.concat([df, df.head(1)]).to_csv(p, index=False)
    assert mri.main(["--run", str(run), "--sets", "paired", "--out", str(tmp_path / "o")]) == 1


def test_tables_carry_the_contract_version_the_combining_rule_reads() -> None:
    # The fusion rule refuses a table whose contract_version it does not know.
    assert st.CONTRACT_VERSION == "1.3"
