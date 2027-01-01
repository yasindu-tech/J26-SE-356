"""Combined screening result endpoint. combine_cli.py is replaced by a fake runner for the route
tests, and SubprocessScreeningRunner is tested with stand-in scripts, so no numpy is needed."""

import json
import sys
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.deps import get_screening_runner
from app.core.config import Settings, get_settings
from app.core.errors import ScreeningRefusedError, ScreeningUnavailableError
from app.main import app
from app.models.audit_log import AuditLogEntry
from app.models.clinician import Clinician
from app.services.screening_service import referral_lines, table_paths
from app.workers.screening_runner import SubprocessScreeningRunner

RESULT = {
    "rule_version": "evidence-rule-1",
    "starting_chance": 0.02,
    "final_chance": 0.0463,
    "range_95": [0.0306, 0.0697],
    "range_if_missing_done": [0.012, 0.21],
    "decision": None,
    "decision_text": "Referral lines not set yet",
    "contributions": [
        {
            "module": "mri",
            "sub_model": "paired",
            "score": 0.9,
            "band": "0.812-1",
            "strength": 2.38,
            "strength_low": 1.54,
            "strength_high": 3.68,
            "direction": "towards Parkinson's",
        }
    ],
    "skipped": [{"module": "voice", "reason": "no strength table for this model"}],
    "range_crosses_a_line": False,
    "suggest_next": [],
    "notes": ["Based on a single test: wide uncertainty."],
}
ANSWER = {
    "result": RESULT,
    "chance_at_prevalence": {"0.01": 0.0235, "0.02": 0.0463, "0.05": 0.1113},
    "tables": [{"module": "mri", "sub_model": "paired", "model_version": "mri-fs3-paired-r1"}],
    "ignored_tables": [],
}
REQUEST = {
    "tests": [
        {
            "module": "mri",
            "usable": True,
            "score": 0.9,
            "model_version": "mri-fs3-paired-r1",
            "sub_model": "paired",
        },
        {"module": "voice", "usable": True, "score": 0.4, "model_version": "voice-1"},
    ],
    "starting_chance": 0.02,
}


class FakeRunner:
    def __init__(self, answer: dict | Exception) -> None:
        self.answer = answer
        self.requests: list[dict] = []

    def run(self, request: dict) -> dict:
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def screening_env(tmp_path: Path) -> Generator[tuple[Settings, FakeRunner], None, None]:
    table = tmp_path / "mri" / "artifacts" / "strength_tables" / "strength_table_paired.json"
    table.parent.mkdir(parents=True)
    table.write_text("{}")
    settings = Settings(fusion_tables_root=tmp_path)
    runner = FakeRunner(ANSWER)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_screening_runner] = lambda: runner
    yield settings, runner
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_screening_runner, None)


def auth(client: TestClient) -> dict[str, str]:
    token = client.post(
        "/api/v1/auth/login",
        json={"username": "j.fernando", "password": "correct-horse-battery-staple"},
    ).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_combine_returns_the_result_and_stores_no_scores(
    client: TestClient, seeded_clinician: Clinician, screening_env, db_session: Session
) -> None:
    settings, runner = screening_env
    r = client.post("/api/v1/screening/combine", json=REQUEST, headers=auth(client))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] is None and body["lines"] is None
    assert body["chance_at_prevalence"]["0.05"] == pytest.approx(0.1113)
    sent = runner.requests[0]
    assert sent["lines"] is None and sent["starting_chance"] == 0.02
    assert sent["table_paths"] and sent["table_paths"][0].endswith("strength_table_paired.json")
    entry = db_session.query(AuditLogEntry).filter_by(action="screening_combine").one()
    assert entry.detail == "mri"  # which modules counted; never scores or names


def test_lines_are_sent_only_when_both_are_set(screening_env) -> None:
    settings, _ = screening_env
    assert referral_lines(settings) is None
    assert referral_lines(Settings(referral_line_low=0.01)) is None
    assert referral_lines(Settings(referral_line_low=0.01, referral_line_high=0.05)) == [0.01, 0.05]
    with pytest.raises(ScreeningUnavailableError):
        referral_lines(Settings(referral_line_low=0.05, referral_line_high=0.01))


def test_table_paths_find_each_modules_tables(screening_env) -> None:
    settings, _ = screening_env
    assert len(table_paths(settings)) == 1


def test_needs_sign_in(client: TestClient, screening_env) -> None:
    # 401 or 403 depending on the FastAPI version's bearer check; never a result
    assert client.post("/api/v1/screening/combine", json=REQUEST).status_code in (401, 403)


@pytest.mark.parametrize(
    "change",
    [
        {"starting_chance": 0},
        {"starting_chance": 1.5},
        {"tests": [REQUEST["tests"][0], REQUEST["tests"][0]]},  # two MRI results
        {"tests": [{"module": "mri", "usable": True}]},  # usable but no score
        {"tests": [{"module": "mri", "usable": True, "score": 1.2}]},
        {"tests": [{"module": "datscan", "usable": True, "score": 0.5}]},
    ],
)
def test_bad_requests_are_refused(
    client: TestClient, seeded_clinician: Clinician, screening_env, change: dict
) -> None:
    r = client.post("/api/v1/screening/combine", json=REQUEST | change, headers=auth(client))
    assert r.status_code == 422


def test_refusal_from_the_rule_is_passed_on(
    client: TestClient, seeded_clinician: Clinician, screening_env
) -> None:
    _, runner = screening_env
    runner.answer = ScreeningRefusedError("mri: rebuild the table for the model the app runs")
    r = client.post("/api/v1/screening/combine", json=REQUEST, headers=auth(client))
    assert r.status_code == 422 and r.json()["error"]["code"] == "SCREENING_REFUSED"


def _script(tmp_path: Path, body: str) -> Settings:
    script = tmp_path / "fake_combine.py"
    script.write_text(body)
    return Settings(fusion_python=sys.executable, fusion_script=script)


def test_runner_reads_the_answer(tmp_path: Path) -> None:
    body = f"import json, sys\njson.load(sys.stdin)\nprint(json.dumps({ANSWER!r}))\n"
    out = SubprocessScreeningRunner(_script(tmp_path, body)).run({"tests": []})
    assert out["result"]["final_chance"] == pytest.approx(0.0463)


def test_runner_turns_a_rule_error_into_a_refusal(tmp_path: Path) -> None:
    body = "import json\nprint(json.dumps({'error': 'bad version'}))\nraise SystemExit(2)\n"
    with pytest.raises(ScreeningRefusedError, match="bad version"):
        SubprocessScreeningRunner(_script(tmp_path, body)).run({})


@pytest.mark.parametrize("body", ["raise SystemExit(1)\n", "print('not json')\n"])
def test_runner_failure_is_unavailable_not_a_result(tmp_path: Path, body: str) -> None:
    with pytest.raises(ScreeningUnavailableError):
        SubprocessScreeningRunner(_script(tmp_path, body)).run({})


def test_runner_reaches_the_real_rule(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    if not Settings().fusion_script.exists():
        pytest.skip("models/fusion/src/combine_cli.py is not in this checkout")
    table = {
        "contract_version": "1.3",
        "module": "mri",
        "sub_model": "paired",
        "model_version": "m1",
        "shuffle_check": "pass",
        "bands": [
            {
                "low": 0.0,
                "high": 0.5,
                "n_pd": 10,
                "n_hc": 30,
                "strength": 0.5,
                "ci_low": 0.3,
                "ci_high": 0.8,
            },
            {
                "low": 0.5,
                "high": 1.0,
                "n_pd": 30,
                "n_hc": 10,
                "strength": 2.0,
                "ci_low": 1.3,
                "ci_high": 3.1,
            },
        ],
    }
    path = tmp_path / "strength_table_paired.json"
    path.write_text(json.dumps(table))
    request = {
        "tests": [
            {
                "module": "mri",
                "usable": True,
                "score": 0.8,
                "model_version": "m1",
                "sub_model": "paired",
            }
        ],
        "starting_chance": 0.02,
        "lines": None,
        "table_paths": [str(path)],
    }
    out = SubprocessScreeningRunner(Settings()).run(request)
    odds = 0.02 / 0.98 * 2.0
    assert out["result"]["final_chance"] == pytest.approx(odds / (1 + odds))
