"""Tests for evidence_rule.py: every safety rule has a test that proves it is enforced."""

from __future__ import annotations

import json
import math
from pathlib import Path

import evidence_rule as er
import pytest
from evidence_rule import EvidenceRuleError, ModuleResult


def _table(module, version, bands, sub_model=None, contract="1.3", check="pass: ok"):
    return {
        "contract_version": contract,
        "module": module,
        "sub_model": sub_model,
        "model_version": version,
        "shuffle_check": check,
        "bands": [
            {
                "low": lo,
                "high": hi,
                "n_pd": 50,
                "n_hc": 50,
                "strength": s,
                "ci_low": a,
                "ci_high": b,
            }
            for lo, hi, s, a, b in bands
        ],
    }


# Made-up tables for the tests (the real MRI numbers are only used where named).
MRI = _table(
    "mri",
    "mri-v2",
    [(0.0, 0.51, 0.45, 0.33, 0.61), (0.51, 0.81, 1.08, 0.89, 1.32), (0.81, 1.0, 2.38, 1.54, 3.68)],
    sub_model="paired",
)
VOICE = _table("voice", "voice-1", [(0.0, 0.5, 0.5, 0.3, 0.8), (0.5, 1.0, 3.0, 2.0, 4.5)])
TAP = _table("tapping", "tap-1", [(0.0, 0.5, 0.6, 0.4, 0.9), (0.5, 1.0, 2.0, 1.3, 3.1)])


@pytest.fixture
def tables(tmp_path: Path):
    paths = []
    for i, t in enumerate([MRI, VOICE, TAP]):
        p = tmp_path / f"t{i}.json"
        p.write_text(json.dumps(t))
        paths.append(p)
    return er.load_tables(paths)


def _all(mri=0.9, voice=0.7, tap=0.7):
    return [
        ModuleResult("mri", True, mri, model_version="mri-v2", sub_model="paired"),
        ModuleResult("voice", True, voice, model_version="voice-1"),
        ModuleResult("tapping", True, tap, model_version="tap-1"),
    ]


def test_final_odds_are_starting_odds_times_each_strength(tables) -> None:
    r = er.combine(_all(), tables, 0.02, None)
    odds = 0.02 / 0.98 * 2.38 * 3.0 * 2.0
    assert r.final_chance == pytest.approx(odds / (1 + odds))
    assert [c.strength for c in r.contributions] == [2.38, 3.0, 2.0]
    # the explanation is exact: contributions multiply back to the result
    prod = math.prod(c.strength for c in r.contributions)
    assert 0.02 / 0.98 * prod == pytest.approx(r.final_chance / (1 - r.final_chance))


def test_a_missing_test_is_skipped_never_counted_as_normal(tables) -> None:
    with_voice_missing = er.combine(_all()[::2], tables, 0.02, None)  # mri and tapping only
    odds = 0.02 / 0.98 * 2.38 * 2.0
    assert with_voice_missing.final_chance == pytest.approx(odds / (1 + odds))
    assert er.Skipped("voice", "not captured") in with_voice_missing.skipped
    # "normal" voice would have pulled it down by x0.5; missing must not
    normal_voice = er.combine(_all(voice=0.1), tables, 0.02, None)
    assert with_voice_missing.final_chance > normal_voice.final_chance


def _logit_width(r):
    lo, hi = (math.log(x / (1 - x)) for x in r.range_if_missing_done)
    return hi - lo


def test_each_missing_test_widens_where_the_result_could_land(tables) -> None:
    # CLAUDE.md 3.5: uncertainty must widen honestly when inputs are missing
    full = er.combine(_all(), tables, 0.02, None)
    two = er.combine(_all()[:2], tables, 0.02, None)
    one = er.combine(_all()[:1], tables, 0.02, None)
    assert _logit_width(full) < _logit_width(two) < _logit_width(one)
    assert "single test" in " ".join(one.notes)


def test_with_nothing_missing_both_ranges_agree(tables) -> None:
    r = er.combine(_all(), tables, 0.02, None)
    assert r.range_if_missing_done == pytest.approx(r.range_95)


def test_range_of_done_tests_does_not_pretend_to_widen(tables) -> None:
    # documents the trap: the strength-uncertainty range alone gets narrower with fewer tests
    full = er.combine(_all(), tables, 0.02, None)
    one = er.combine(_all()[:1], tables, 0.02, None)
    width = lambda r: math.log(r.range_95[1] / r.range_95[0])  # noqa: E731
    assert width(one) < width(full)


def test_unusable_test_is_skipped_with_its_reason(tables) -> None:
    tests = _all()
    tests[1] = ModuleResult("voice", False, None, reason="clipped audio", model_version="voice-1")
    r = er.combine(tests, tables, 0.02, None)
    assert er.Skipped("voice", "clipped audio") in r.skipped
    assert [c.module for c in r.contributions] == ["mri", "tapping"]


def test_no_usable_test_gives_no_result(tables) -> None:
    r = er.combine([], tables, 0.02, (0.02, 0.05))
    assert r.final_chance is None and r.decision is None
    assert "No result" in r.decision_text


def test_three_results_from_two_lines(tables) -> None:
    lines = (0.015, 0.05)
    low = er.combine(_all(mri=0.1, voice=0.1, tap=0.1), tables, 0.02, lines)
    mid = er.combine(_all(mri=0.6, voice=0.1, tap=0.7), tables, 0.02, lines)
    high = er.combine(_all(), tables, 0.02, lines)
    assert (low.decision, mid.decision, high.decision) == ("no_referral", "retest", "refer")
    assert high.decision_text == "Refer to a specialist"


def test_no_decision_until_lines_are_set(tables) -> None:
    r = er.combine(_all(), tables, 0.02, None)
    assert r.decision is None and r.decision_text == "Referral lines not set yet"


def test_middle_result_suggests_the_missing_test(tables) -> None:
    r = er.combine(_all(mri=0.6, tap=0.7)[::2], tables, 0.02, (0.015, 0.05))
    assert r.decision == "retest"
    assert r.suggest_next == ["voice"]  # walking is not suggested: it has no table yet


def test_walking_without_a_table_is_skipped_and_explained(tables) -> None:
    tests = [*_all(), ModuleResult("gait", True, 0.8, model_version="gait-1")]
    r = er.combine(tests, tables, 0.02, None)
    assert any(s.module == "gait" and "shown beside" in s.reason for s in r.skipped)


def test_direction_comes_from_the_range(tables) -> None:
    r = er.combine(_all(mri=0.6), tables, 0.02, None)
    mri = r.contributions[0]
    assert mri.strength == 1.08 and mri.direction == "no information"  # range 0.89-1.32 holds 1


@pytest.mark.parametrize(
    "change, why",
    [
        ({"contract_version": "1.1"}, "not supported"),
        ({"shuffle_check": "CHECK: leak?"}, "shuffle check"),
        ({"module": "eeg"}, "unknown module"),
    ],
)
def test_bad_tables_are_refused(tmp_path: Path, change, why) -> None:
    p = tmp_path / "t.json"
    p.write_text(json.dumps({**VOICE, **change}))
    with pytest.raises(EvidenceRuleError, match=why):
        er.load_table(p)


def test_falling_strengths_are_refused(tmp_path: Path) -> None:
    bad = _table("voice", "v", [(0.0, 0.5, 2.0, 1.5, 2.5), (0.5, 1.0, 1.0, 0.8, 1.2)])
    p = tmp_path / "t.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(EvidenceRuleError, match="rise"):
        er.load_table(p)


def test_gap_between_bands_is_refused(tmp_path: Path) -> None:
    bad = _table("voice", "v", [(0.0, 0.4, 0.5, 0.3, 0.8), (0.5, 1.0, 3.0, 2.0, 4.5)])
    p = tmp_path / "t.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(EvidenceRuleError, match="gap"):
        er.load_table(p)


def test_model_table_mismatch_is_refused(tables) -> None:
    tests = _all()
    tests[0] = ModuleResult("mri", True, 0.9, model_version="mri-v1", sub_model="paired")
    with pytest.raises(EvidenceRuleError, match="rebuild the table"):
        er.combine(tests, tables, 0.02, None)


@pytest.mark.parametrize(
    "start, lines, why",
    [(0.0, None, "starting chance"), (0.02, (0.05, 0.02), "low < high"), (1.2, None, "starting")],
)
def test_bad_settings_are_refused(tables, start, lines, why) -> None:
    with pytest.raises(EvidenceRuleError, match=why):
        er.combine(_all(), tables, start, lines)


def test_two_results_for_one_module_are_refused(tables) -> None:
    with pytest.raises(EvidenceRuleError, match="one result per module"):
        er.combine([*_all(), _all()[0]], tables, 0.02, None)


def test_score_outside_zero_to_one_is_refused(tables) -> None:
    with pytest.raises(EvidenceRuleError, match="outside 0 to 1"):
        er.combine(_all(voice=1.4), tables, 0.02, None)


def test_range_contains_the_result(tables) -> None:
    r = er.combine(_all(), tables, 0.02, None)
    assert r.range_95[0] < r.final_chance < r.range_95[1]


def test_reference_table_builder_writes_a_contract_the_rule_reads() -> None:
    # The MRI builder is the reference code teammates copy; its tables must be readable here.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "mri" / "src"))
    import strength_table

    assert strength_table.CONTRACT_VERSION in er.SUPPORTED_CONTRACTS
