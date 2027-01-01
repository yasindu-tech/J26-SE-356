"""Tests for models/mri/src/cloud_status.py (the monitor's Cloud page)."""

from __future__ import annotations

from pathlib import Path

import cloud_status as c
import pytest
from progress import RunRecorder, read_events

STAT_A = "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n"
STAT_B = "cpu  400 0 100 1100 0 0 0 0 0 0\ncpu0 1 2 3 4\n"
MEMINFO = "MemTotal:       16000000 kB\nMemFree:  1000 kB\nMemAvailable:    4000000 kB\n"


def test_cpu_percent_between_two_samples() -> None:
    a, b = c.parse_cpu_times(STAT_A), c.parse_cpu_times(STAT_B)
    assert c.cpu_percent(a, b) == 50.0  # 300 busy of 600 jiffies
    assert c.cpu_percent(None, b) is None


def test_meminfo_parsed_and_broken_file_gives_none() -> None:
    m = c.parse_meminfo(MEMINFO)
    assert m == {"total_gb": 16.0, "used_gb": 12.0, "available_share": 0.25}
    assert c.parse_meminfo("MemFree: 1 kB\n") is None


def test_machine_reader_uses_a_proc_folder(tmp_path: Path) -> None:
    (tmp_path / "stat").write_text(STAT_A)
    (tmp_path / "meminfo").write_text(MEMINFO)
    (tmp_path / "uptime").write_text("7200.5 100.0\n")
    for pid, name in (("11", "eddy_cpu"), ("12", "eddy_cpu"), ("13", "python3")):
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "comm").write_text(name + "\n")
    r = c.MachineReader(tmp_path)
    (tmp_path / "stat").write_text(STAT_B)
    assert r.cpu_percent() == 50.0
    assert r.eddy_processes() == 2
    assert r.uptime_seconds() == 7200.5


def test_machine_reader_off_linux_says_unknown(tmp_path: Path) -> None:
    r = c.MachineReader(tmp_path / "missing")
    assert (r.cpu_percent(), r.memory(), r.eddy_processes(), r.uptime_seconds()) == (
        None,
        None,
        None,
        None,
    )


def _run(runs: Path, people: list[str], finish: int, jobs: int = 2) -> list[dict]:
    """A DTI run where the first ``finish`` people took one hour each."""
    rec = RunRecorder("dti", people, ["eddy"], runs_dir=runs, jobs=jobs)
    path = rec.path
    for s in people[:finish]:
        rec.subject_start(s)
        rec.subject_end(s, "ok")
    events = read_events(path)
    t0 = events[0]["t"]
    for e in events:  # stretch each person to exactly 3600 s
        if e["type"] == "subject_start":
            e["t"] = t0
        if e["type"] == "subject_end":
            e["t"] = t0 + 3600.0
    return events


def test_plan_projects_time_and_cost(tmp_path: Path) -> None:
    events = _run(tmp_path, [f"s{i}" for i in range(10)], finish=4, jobs=2)
    now = events[0]["t"] + 7200.0
    cfg = c.CloudConfig(hourly_price=0.73, disk_price=0.0, project_people=104, credits=100)
    p = c.plan([events], now, cfg)
    assert p["avg_person_seconds"] == 3600 and p["jobs"] == 2
    assert p["people_per_hour"] == 2.0
    assert p["project"]["left"] == 100
    assert p["project"]["eta_seconds"] == 100 * 3600 // 2  # 100 people, 2 at a time
    assert p["batch"]["eta_seconds"] == 6 * 3600 // 2
    assert p["cost"]["per_person"] == pytest.approx(0.365)  # half an hour of a $0.73 machine
    assert p["cost"]["remaining"] == pytest.approx(36.5)


def test_reused_people_do_not_count_as_speed(tmp_path: Path) -> None:
    rec = RunRecorder("dti", ["a"], ["eddy"], runs_dir=tmp_path)
    rec.subject_start("a")
    rec.subject_end("a", "ok")  # finishes instantly: outputs reused
    assert c.processed_person_seconds([read_events(rec.path)]) == []


def test_no_runs_gives_an_empty_plan() -> None:
    p = c.plan([], 0.0, c.CloudConfig())
    assert p["batch"] is None and p["project"]["eta_seconds"] is None
    assert p["cost"]["projected_total"] is None


def _state(**over) -> dict:
    health = {
        "disk_used_share": 0.3,
        "memory": {"available_share": 0.5},
        "cpu_percent": 90.0,
        "eddy_running": 4,
    }
    batch = {"status": "running", "running": 4, "last_event_age_seconds": 30}
    cost = {"projected_total": 50.0, "credits": 100.0}
    health.update(over.get("health", {}))
    batch.update(over.get("batch", {}))
    cost.update(over.get("cost", {}))
    return {"health": health, "plan": {"batch": batch, "cost": cost}}


def test_healthy_run_has_no_warnings() -> None:
    assert c.warnings(_state()) == []


@pytest.mark.parametrize(
    ("over", "text"),
    [
        ({"health": {"disk_used_share": 0.9}}, "Disk 90% full"),
        ({"health": {"memory": {"available_share": 0.05}}}, "Memory almost full"),
        ({"batch": {"last_event_age_seconds": 3 * 3600}}, "No progress for 180 min"),
        ({"health": {"cpu_percent": 20.0}}, "CPU under half busy"),
        ({"batch": {"status": "finished"}}, "Batch finished"),
        ({"cost": {"projected_total": 150.0}}, "above your credits"),
    ],
)
def test_each_problem_is_flagged(over: dict, text: str) -> None:
    assert any(text in w for w in c.warnings(_state(**over)))


def test_cloud_state_shows_counts_never_ids(tmp_path: Path) -> None:
    _run(tmp_path, ["1234567", "7654321"], finish=1)
    state = c.cloud_state(tmp_path, tmp_path, c.CloudConfig(), c.MachineReader(tmp_path / "x"))
    text = repr(state)
    assert "1234567" not in text and "7654321" not in text
    assert state["plan"]["project"]["done"] == 1


def test_disk_is_charged_by_its_size() -> None:
    p = c.plan([], 0.0, c.CloudConfig(hourly_price=0.0, disk_gb=73.0, disk_price=0.08))
    assert p["cost"]["rate_per_hour"] == pytest.approx(73.0 * 0.08 / 730.0)


def test_t1_lists_side_by_side_count_as_parallel_jobs(tmp_path: Path) -> None:
    # 4 T1 work lists at once: the plan must count 4 people at a time, not 1
    clock = {"t": 1000.0}
    recs = [
        RunRecorder("t1", [f"{k}{i}" for i in range(3)], ["n4"], runs_dir=tmp_path,
                    clock=lambda: clock["t"])
        for k in "abcd"
    ]
    for k, rec in zip("abcd", recs, strict=True):
        rec.subject_start(f"{k}0")
        clock["t"] += 300
        rec.subject_end(f"{k}0", "ok")
        rec.subject_start(f"{k}1")
    runs = [read_events(p) for p in sorted(tmp_path.glob("t1_*.jsonl"))]
    p = c.plan(runs, clock["t"] + 10, c.CloudConfig(project_people=12, pipeline="t1"))
    assert p["jobs"] == 4
    assert p["batch"]["total"] == 12 and p["batch"]["done"] == 4
