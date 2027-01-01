"""Tests for the PPMI walking-item counter. Synthetic rows only; no PPMI data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import count_ppmi_gait_item as g  # noqa: E402


def make(pd_levels, hc_levels, extra=None):
    rows, status = [], []
    pid = 0
    for grp, levels in (("1", pd_levels), ("2", hc_levels)):
        for lv in levels:
            pid += 1
            rows.append({"PATNO": str(pid), "EVENT_ID": "BL", "NP3GAIT": str(lv), "PDSTATE": ""})
            status.append({"PATNO": str(pid), "COHORT": grp})
    for r in extra or []:
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(status)


def test_counts_and_pooling():
    u, s = make([0] * 20 + [1] * 30 + [2] * 8 + [3] * 4, [0] * 50 + [1] * 12)
    rows, _ = g.baseline_levels(u, s)
    n_pd, n_hc = g.count_table(rows)
    assert n_pd.tolist() == [20, 30, 12]
    assert n_hc.tolist() == [50, 12, 0]


def test_blank_item_is_missing_not_zero():
    u, s = make([1] * 15, [0] * 15)
    u.loc[0, "NP3GAIT"] = ""
    rows, drops = g.baseline_levels(u, s)
    assert drops["walking_item_missing"] == 1
    assert len(rows) == 29
    assert "0" not in set(rows.loc[rows.group == "pd", "level"])


def test_on_state_rows_left_out():
    u, s = make([1] * 15, [0] * 15)
    u.loc[0, "PDSTATE"] = "ON"
    rows, drops = g.baseline_levels(u, s)
    assert drops["rated_in_ON_state"] == 1 and len(rows) == 29


def test_two_baseline_rows_refused():
    u, s = make([1] * 15, [0] * 15)
    extra = u.iloc[[0]].copy()
    with pytest.raises(g.GaitCountError, match="more than one baseline"):
        g.baseline_levels(pd.concat([u, extra]), s)


def test_non_baseline_visits_ignored():
    u, s = make([1] * 15, [0] * 15)
    v = u.copy()
    v["EVENT_ID"] = "V04"
    rows, _ = g.baseline_levels(pd.concat([u, v]), s)
    assert len(rows) == 30


def test_other_cohorts_dropped():
    u, s = make([1] * 15, [0] * 15)
    s.loc[0, "COHORT"] = "4"
    rows, drops = g.baseline_levels(u, s)
    assert drops["not_pd_or_hc_or_no_status"] == 1


def test_one_group_refused():
    u, s = make([1] * 15, [])
    rows, _ = g.baseline_levels(u, s)
    with pytest.raises(g.GaitCountError, match="Both groups"):
        g.count_table(rows)


def test_missing_column_named():
    u, s = make([1] * 15, [0] * 15)
    with pytest.raises(g.GaitCountError, match="NP3GAIT"):
        g.baseline_levels(u.drop(columns=["NP3GAIT"]), s)


def test_small_top_level_merged_down():
    labels, n_pd, n_hc, notes = g.merge_small(
        ["0", "1", "2-3"], np.array([20, 30, 5]), np.array([50, 12, 0])
    )
    assert labels == ["0", "1+2-3"] and n_pd.tolist() == [20, 35] and notes


def test_strengths_rise_with_level():
    u, s = make([0] * 20 + [1] * 30 + [2] * 12, [0] * 50 + [1] * 12)
    t = g.build_table(g.baseline_levels(u, s)[0])
    st_ = [lv["strength"] for lv in t["levels"]]
    assert st_ == sorted(st_) and t["usable_in_app"] is False


def test_perfect_confusion_gives_same_strengths():
    n_pd, n_hc = np.array([20, 30, 12]), np.array([50, 12, 10])
    np.testing.assert_allclose(
        g.through_confusion(n_pd, n_hc, np.eye(3)), g.level_strengths(n_pd, n_hc)
    )


def test_useless_app_level_has_no_strength():
    n_pd, n_hc = np.array([20, 30, 12]), np.array([50, 12, 10])
    same_row = np.full((3, 3), 1 / 3)
    np.testing.assert_allclose(g.through_confusion(n_pd, n_hc, same_row), 1.0)


def test_noisy_app_level_is_weaker():
    n_pd, n_hc = np.array([20, 30, 12]), np.array([50, 12, 10])
    noisy = np.array([[0.6, 0.3, 0.1], [0.3, 0.5, 0.2], [0.1, 0.3, 0.6]])
    clean = g.level_strengths(n_pd, n_hc)
    adj = g.through_confusion(n_pd, n_hc, noisy)
    assert abs(np.log(adj)).max() < abs(np.log(clean)).max()


def test_bad_confusion_refused():
    with pytest.raises(g.GaitCountError):
        g.through_confusion(np.array([1, 2, 3]), np.array([3, 2, 1]), np.ones((3, 3)))
