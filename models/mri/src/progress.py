"""Run events for the MRI pipelines, and the code that turns them into a live status.

A pipeline creates one ``RunRecorder`` per run and reports as it goes:

    rec = RunRecorder("t1", subjects, steps=["n4", "skull", ...])
    rec.subject_start(sid)
    with rec.step(sid, "n4"):
        n4_correct(...)
    rec.subject_end(sid, "ok", metrics={"brain_mask_ml": 1524.0})
    rec.run_end()

Each report is one line of JSON appended to ``data/interim/runs/<pipeline>_<time>.jsonl``.
If an ``events_url`` is given, the same line is also POSTed there (for a dashboard
running on another machine). A failed POST never stops the pipeline.

Privacy: events hold only hashed subject IDs, step names, timings, numeric check
values and failure reasons. Never images, file paths or PPMI subject IDs.

``fold_events`` replays a run's events into the state the dashboard shows. It is a
pure function, so it is tested without running any pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "data" / "interim" / "runs"

log = logging.getLogger("progress")


def pseudonym(subject_id: str) -> str:
    """The only form of a subject ID that ever goes into an event."""
    return hashlib.sha256(subject_id.encode()).hexdigest()[:8]


class RunRecorder:
    """Writes the events of one pipeline run. Safe to use when nothing is listening."""

    def __init__(
        self,
        pipeline: str,
        subjects: list[str],
        steps: list[str],
        runs_dir: Path = RUNS_DIR,
        events_url: str | None = None,
        clock: Any = time.time,
        jobs: int = 1,
        hash_ids: bool = True,
    ) -> None:
        # hash_ids=False is for runs whose items are not people (e.g. the training sets
        # "t1", "dti", "paired"). A purely numeric ID looks like a PPMI subject ID, so it is
        # refused there rather than written out in clear.
        if not hash_ids and any(str(s).isdigit() for s in subjects):
            raise ValueError("hash_ids=False is only for non-person items, not subject IDs")
        self._id = pseudonym if hash_ids else str
        self.pipeline = pipeline
        self.clock = clock
        self.events_url = events_url
        base = f"{pipeline}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(clock()))}"
        runs_dir.mkdir(parents=True, exist_ok=True)
        # Several runs can start in the same second (e.g. 4 T1 work lists at once): claim the
        # file exclusively, and add _2, _3 ... instead of writing into another run's file.
        n = 1
        while True:
            self.run_id = base if n == 1 else f"{base}_{n}"
            self.path = runs_dir / f"{self.run_id}.jsonl"
            try:
                self.path.open("x").close()
                break
            except FileExistsError:
                n += 1
        self._lock = threading.Lock()  # several people may be processed at once (--jobs)
        self._last_note: dict[tuple[str, str], float] = {}
        self._emit(
            "run_start",
            subjects=[self._id(s) for s in subjects],
            steps=steps,
            jobs=jobs,
        )

    def _emit(self, kind: str, **fields: Any) -> None:
        event = {
            "t": round(self.clock(), 3),
            "run": self.run_id,
            "pipeline": self.pipeline,
            "type": kind,
            **fields,
        }
        line = json.dumps(event)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")
        if self.events_url:
            try:
                req = urllib.request.Request(
                    self.events_url,
                    data=line.encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=2).close()
            except OSError as exc:  # dashboard down or unreachable: keep processing
                log.warning("could not send event to %s: %s", self.events_url, exc)

    def subject_start(self, subject_id: str) -> None:
        self._emit("subject_start", subject=self._id(subject_id))

    @contextmanager
    def step(self, subject_id: str, step: str) -> Iterator[None]:
        """Time one step. Records a failure, then re-raises, if the step raises."""
        sid = self._id(subject_id)
        self._emit("step_start", subject=sid, step=step)
        start = self.clock()
        try:
            yield
        except BaseException:
            self._emit(
                "step_end", subject=sid, step=step, ok=False, seconds=round(self.clock() - start, 2)
            )
            raise
        self._emit(
            "step_end", subject=sid, step=step, ok=True, seconds=round(self.clock() - start, 2)
        )

    def note(self, subject_id: str, step: str, text: str, every_s: float = 10.0) -> None:
        """Latest status line from a long-running tool (e.g. eddy --verbose).

        Throttled to one event per ``every_s`` seconds per person. Lines containing a
        path separator are dropped, because tool output can echo file names, and file
        names carry PPMI subject IDs.
        """
        text = " ".join(text.split())[:120]
        if not text or "/" in text or "\\" in text:
            return
        key = (self._id(subject_id), step)
        now = self.clock()
        if now - self._last_note.get(key, -1e9) < every_s:
            return
        self._last_note[key] = now
        self._emit("step_note", subject=key[0], step=step, text=text)

    def subject_end(
        self,
        subject_id: str,
        status: str,
        reason: str = "",
        metrics: dict[str, float | None] | None = None,
    ) -> None:
        clean = {k: v for k, v in (metrics or {}).items() if isinstance(v, int | float)}
        self._emit(
            "subject_end",
            subject=self._id(subject_id),
            status=status,
            reason=reason,
            metrics=clean,
        )

    def report(self, subject_id: str, data: dict[str, Any]) -> None:
        """Attach a result summary to one item (used by model training).

        Only aggregate numbers belong here (counts, metrics, control results), never
        per-person rows. ``data`` must be JSON-serialisable.
        """
        self._emit("report", subject=self._id(subject_id), data=data)

    def run_end(self) -> None:
        self._emit("run_end")


class NullRecorder:
    """Used when a pipeline function is called without a recorder (tests, single calls)."""

    def subject_start(self, subject_id: str) -> None:  # noqa: D102
        return

    @contextmanager
    def step(self, subject_id: str, step: str) -> Iterator[None]:  # noqa: D102
        yield

    def note(self, *args: Any, **kwargs: Any) -> None:  # noqa: D102
        return

    def subject_end(self, *args: Any, **kwargs: Any) -> None:  # noqa: D102
        return

    def report(self, *args: Any, **kwargs: Any) -> None:  # noqa: D102
        return

    def run_end(self) -> None:  # noqa: D102
        return


# ---------------------------------------------------------------- reading runs


def read_events(path: Path) -> list[dict]:
    """All events in a run file. A half-written last line (run in progress) is skipped."""
    events = []
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def latest_run(pipeline: str, runs_dir: Path = RUNS_DIR) -> Path | None:
    files = sorted(runs_dir.glob(f"{pipeline}_*.jsonl"))
    return files[-1] if files else None


# A step that took less than this was reused from an earlier run (its outputs already
# existed), so it says nothing about how long the step really takes.
CACHED_BELOW_S = 1.0
REUSED_SUBJECT_BELOW_S = 60.0


def step_durations(events: list[dict]) -> dict[str, list[float]]:
    """Real (not reused) durations of every successful step in one run."""
    out: dict[str, list[float]] = {}
    for e in events:
        if e.get("type") == "step_end" and e.get("ok") and e.get("seconds", 0) >= CACHED_BELOW_S:
            out.setdefault(e["step"], []).append(float(e["seconds"]))
    return out


def expected_step_seconds(runs: list[list[dict]]) -> dict[str, float]:
    """Typical (median) time per step, learned from finished steps in these runs."""
    pooled: dict[str, list[float]] = {}
    for events in runs:
        for step, secs in step_durations(events).items():
            pooled.setdefault(step, []).extend(secs)
    return {k: sorted(v)[len(v) // 2] for k, v in pooled.items() if v}


def _progress(elapsed: float | None, expected: float | None) -> int | None:
    """Estimated percent of a running step. Capped at 99 until it really finishes."""
    if elapsed is None or not expected:
        return None
    return min(99, int(100 * elapsed / expected))


def fold_events(events: list[dict], now: float, expected: dict[str, float] | None = None) -> dict:
    """Replay events into the dashboard state for one run.

    ``expected`` (step -> typical seconds, from earlier finished steps) turns the
    time spent on a running step into an estimated percentage. FSL eddy reports
    no progress itself, so this estimate is the best available.
    """
    expected = expected or {}
    state: dict[str, Any] = {
        "run": None,
        "pipeline": None,
        "started": None,
        "finished": None,
        "steps": [],
        "subjects": {},
        "order": [],
    }
    # Runs that started in the same second used to share one file: then it holds several
    # run_start events. Each is one more process working at once, and the file is finished
    # only when every one of them has ended.
    starts = ends = 0
    for e in events:
        kind = e.get("type")
        if kind == "run_start":
            starts += 1
            jobs = max(1, int(e.get("jobs", 1)))
            if starts == 1:
                state.update(
                    run=e["run"],
                    pipeline=e["pipeline"],
                    started=e["t"],
                    steps=e["steps"],
                    jobs=jobs,
                )
            else:
                state["jobs"] += jobs
                state["steps"] += [st for st in e["steps"] if st not in state["steps"]]
            for s in e["subjects"]:
                if s in state["subjects"]:
                    continue
                state["subjects"][s] = {
                    "id": s,
                    "state": "waiting",
                    "step": None,
                    "step_started": None,
                    "started": None,
                    "ended": None,
                    "durations": {},
                    "failed_step": None,
                    "reason": "",
                    "metrics": {},
                    "note": "",
                    "report": None,
                }
                state["order"].append(s)
            continue
        sub = state["subjects"].get(e.get("subject", ""))
        if kind == "run_end":
            ends += 1
            if ends >= starts:
                state["finished"] = e["t"]
        elif sub is None:
            continue
        elif kind == "subject_start":
            sub.update(state="running", started=e["t"])
        elif kind == "step_start":
            sub.update(state="running", step=e["step"], step_started=e["t"], note="")
        elif kind == "step_note":
            if sub["step"] == e["step"]:
                sub["note"] = e["text"]
        elif kind == "step_end":
            sub["durations"][e["step"]] = e["seconds"]
            sub["step"], sub["step_started"] = None, None
            if not e["ok"]:
                sub["failed_step"] = e["step"]
        elif kind == "report":
            sub["report"] = e.get("data")
        elif kind == "subject_end":
            sub.update(
                state="done" if e["status"] == "ok" else "failed",
                ended=e["t"],
                reason=e.get("reason", ""),
                metrics=e.get("metrics", {}),
                step=None,
            )

    subs = [state["subjects"][s] for s in state["order"]]
    if state["finished"]:
        for s in subs:  # a run that ended leaves nobody "running"
            if s["state"] == "running":
                s.update(
                    state="failed", reason=s["reason"] or "run ended before this person finished"
                )

    done = [s for s in subs if s["state"] == "done"]
    # A person whose whole run took under a minute was reused from earlier outputs, not
    # processed; counting them would make the average and time-left far too optimistic.
    per_subject = [
        s["ended"] - s["started"]
        for s in done
        if s["started"] and s["ended"] and s["ended"] - s["started"] >= REUSED_SUBJECT_BELOW_S
    ]
    avg = sum(per_subject) / len(per_subject) if per_subject else None
    remaining = sum(s["state"] in ("waiting", "running") for s in subs)
    running_now = [s for s in subs if s["state"] == "running"]
    current = running_now[0] if running_now else None
    jobs = state.get("jobs", 1)

    step_stats = []
    for st in state["steps"]:
        finished = [
            s["durations"][st] for s in subs if st in s["durations"] and s["failed_step"] != st
        ]
        times = [t for t in finished if t >= CACHED_BELOW_S]  # reused steps say nothing about speed
        step_stats.append(
            {
                "step": st,
                "done": len(finished),
                "failed": sum(s["failed_step"] == st for s in subs),
                "avg_seconds": round(sum(times) / len(times), 1) if times else None,
            }
        )

    end = state["finished"] or now
    return {
        "run": state["run"],
        "pipeline": state["pipeline"],
        "status": "finished" if state["finished"] else ("running" if state["run"] else "no run"),
        "started": state["started"],
        "elapsed_seconds": round(end - state["started"], 1) if state["started"] else 0,
        "total": len(subs),
        "done": len(done),
        "failed": sum(s["state"] == "failed" for s in subs),
        "running": sum(s["state"] == "running" for s in subs),
        "waiting": sum(s["state"] == "waiting" for s in subs),
        "avg_seconds_per_subject": round(avg, 1) if avg else None,
        # with --jobs N, N people are processed at once, so the queue empties N times faster
        "eta_seconds": round(avg * remaining / jobs, 0)
        if avg and remaining and not state["finished"]
        else None,
        "jobs": jobs,
        "running_now": [
            {
                "id": s["id"],
                "step": s["step"],
                "step_seconds": round(now - s["step_started"], 1) if s["step_started"] else None,
                "note": s.get("note", ""),
                "expected_seconds": expected.get(s["step"] or ""),
                "pct": _progress(
                    now - s["step_started"] if s["step_started"] else None,
                    expected.get(s["step"] or ""),
                ),
            }
            for s in running_now
        ],
        "current": None
        if current is None
        else {
            "id": current["id"],
            "step": current["step"],
            "step_seconds": round(now - current["step_started"], 1)
            if current["step_started"]
            else None,
            "subject_seconds": round(now - current["started"], 1) if current["started"] else None,
            "note": current.get("note", ""),
            "expected_seconds": expected.get(current["step"] or ""),
            "pct": _progress(
                now - current["step_started"] if current["step_started"] else None,
                expected.get(current["step"] or ""),
            ),
        },
        "steps": step_stats,
        "subjects": subs,
    }


# ---------------------------------------------------------------- all runs together

STOPPED_REASON = "run stopped before this item finished"
# A run without a run_end that wrote an event this recently is still working: several runs can
# go side by side (for example 4 T1 work lists at once). Older silent runs count as stopped.
LIVE_IDLE_S = 3600.0


def _is_live(events: list[dict], now: float) -> bool:
    return bool(events) and not any(e["type"] == "run_end" for e in events) and (
        now - events[-1]["t"] < LIVE_IDLE_S
    )


def _run_start(events: list[dict]) -> dict | None:
    return next((e for e in events if e.get("type") == "run_start"), None)


def combine_runs(
    runs: list[list[dict]], now: float, expected: dict[str, float] | None = None
) -> dict:
    """One view over every run of a pipeline, instead of only the newest run.

    Each person (or training set) appears once, with the result of the most recent run that
    actually worked on them. Someone queued in the newest run but not reached yet keeps
    their earlier result. Someone a run started but never finished, in a run that is not the
    newest, is shown as failed with ``STOPPED_REASON``.

    A rerun that only reused earlier outputs (every step under ``CACHED_BELOW_S``) keeps
    the step times of the earlier run that really did the work, marked ``reused``.

    Live parts (status, elapsed time, time left, who is running now) come from the newest
    run, or, when several runs are still working side by side (``_is_live``), from all of
    them together: none of their people is marked stopped, and the time left counts them as
    running at once. Step averages use every run.
    """
    runs = sorted((r for r in runs if _run_start(r)), key=lambda r: _run_start(r)["t"])
    if not runs:
        return fold_events([], now, expected) | {"runs_combined": 0, "latest_run": None}
    latest = fold_events(runs[-1], now, expected)
    last = len(runs) - 1
    newest_open = not any(e["type"] == "run_end" for e in runs[last])
    # the newest run is live until it ends (as before); an older one only if it wrote recently
    live_running = [
        i for i in range(len(runs)) if _is_live(runs[i], now) or (i == last and newest_open)
    ]
    live = sorted(set(live_running) | {last})

    order: list[str] = []
    steps: list[str] = []
    chosen: dict[str, tuple[str, list[dict]]] = {}  # item -> (run id, its events)
    real_steps: dict[str, dict[str, float]] = {}  # item -> step -> last real duration
    for i, events in enumerate(runs):
        start = _run_start(events)
        steps += [s for s in start["steps"] if s not in steps]
        order += [s for s in start["subjects"] if s not in order]
        per_item: dict[str, list[dict]] = {}
        for e in events:
            if "subject" in e:
                per_item.setdefault(e["subject"], []).append(e)
        for item, evs in per_item.items():
            for e in evs:
                if e["type"] == "step_end" and e.get("ok") and e["seconds"] >= CACHED_BELOW_S:
                    real_steps.setdefault(item, {})[e["step"]] = e["seconds"]
            if i not in live and not any(e["type"] == "subject_end" for e in evs):
                evs = [
                    *evs,
                    {
                        "t": evs[-1]["t"],
                        "type": "subject_end",
                        "subject": item,
                        "status": "failed",
                        "reason": STOPPED_REASON,
                    },
                ]
            chosen[item] = (start["run"], evs)

    first = _run_start(runs[0])
    merged = [
        {
            "t": first["t"],
            "run": "all",
            "pipeline": first["pipeline"],
            "type": "run_start",
            "subjects": order,
            "steps": steps,
            # people processed at once: every run still working counts, each with its own jobs
            "jobs": sum(fold_events(runs[i], now, expected).get("jobs", 1) for i in live_running)
            or latest.get("jobs", 1),
        }
    ]
    merged += sorted((e for _, evs in chosen.values() for e in evs), key=lambda e: e["t"])
    if not live_running:
        merged.append({"t": max(e["t"] for e in runs[-1]), "type": "run_end"})
    state = fold_events(merged, now, expected)
    for sub in state["subjects"]:
        sub["from_run"] = chosen[sub["id"]][0] if sub["id"] in chosen else None
        real = real_steps.get(sub["id"], {})
        quick = sub["durations"] and all(v < CACHED_BELOW_S for v in sub["durations"].values())
        if sub["state"] == "done" and quick and real:
            sub["durations"] = {k: real.get(k, v) for k, v in sub["durations"].items()}
            sub["reused"] = True
    if len(live_running) > 1:
        # several runs working side by side: one live picture over all of them
        started = min(_run_start(runs[i])["t"] for i in live_running)
        state.update(
            status="running",
            started=started,
            elapsed_seconds=round(now - started, 1),
            runs_live=len(live_running),
        )
    else:
        state.update(
            status=latest["status"],
            started=latest["started"],
            elapsed_seconds=latest["elapsed_seconds"],
            eta_seconds=latest["eta_seconds"],
            runs_live=len(live_running),
        )
    state.update(run="all", runs_combined=len(runs), latest_run=latest["run"])
    return state


def training_history(runs: list[list[dict]]) -> list[dict]:
    """Every training result ever reported, newest first (one row per run and set)."""
    rows = []
    for events in runs:
        for e in events:
            if e.get("type") != "report" or not isinstance(e.get("data"), dict):
                continue
            r = e["data"]
            main = next(
                (m for m in r.get("models", []) if m.get("model") == r.get("main_model")), None
            )
            if main is None:
                continue
            rows.append(
                {
                    "run": e["run"],
                    "t": e["t"],
                    "set": r.get("name"),
                    "valid": r.get("valid"),
                    "n": r.get("n"),
                    "n_pd": r.get("n_pd"),
                    "n_features": r.get("n_features"),
                    "split": r.get("split", {}),
                    "model": main["model"],
                    "auc_mean": main.get("auc_mean"),
                    "auc_ci": main.get("auc_ci"),
                    "bal_acc_mean": main.get("bal_acc_mean"),
                    "sensitivity": main.get("sensitivity"),
                    "specificity": main.get("specificity"),
                    "auc_vs_age_sex": main.get("auc_vs_age_sex"),
                }
            )
    return sorted(rows, key=lambda r: r["t"], reverse=True)
