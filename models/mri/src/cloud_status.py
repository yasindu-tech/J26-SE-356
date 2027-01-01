"""What the monitor's Cloud page shows: progress, finish time, cost and machine health.

Read from the DTI run events (hashed IDs and timings only, see progress.py) and from the
machine itself (/proc on Linux). Nothing identifying leaves this module: the page gets
counts, times and money only.

Cost figures are ESTIMATES from this machine's runs and the prices given on the command
line. The real bill is on the AWS Billing page: idle time outside runs, earlier sessions
and other services are not counted here.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from progress import REUSED_SUBJECT_BELOW_S, combine_runs, fold_events, read_events

HOURS_PER_MONTH = 730.0  # AWS prices disk per GB-month; this turns it into per hour
STALL_AFTER_S = 45 * 60  # a running batch with no event for this long is flagged
DISK_WARN = 0.85  # share of the disk used
MEM_WARN = 0.10  # share of memory still available
CPU_LOW = 50.0  # % busy while people run: the machine could take more jobs


@dataclass(frozen=True)
class CloudConfig:
    instance: str = "c6i.2xlarge"
    hourly_price: float = 0.34  # USD/hour on-demand, us-east-1: check the AWS price page
    disk_price: float = 0.08  # USD per GB-month, gp3
    disk_gb: float = 60.0  # size of the EBS disk you created (billed whether full or not)
    credits: float = 100.0  # USD of credits on the account
    project_people: int = 527  # everyone the full run must process (PPMI + Brno)
    pipeline: str = "dti"  # which runs the page follows: "dti" batches or "t1" work lists


# ---------------------------------------------------------------- machine health


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def parse_cpu_times(stat_text: str) -> tuple[float, float]:
    """(busy, total) jiffies from the first line of /proc/stat."""
    parts = [float(x) for x in stat_text.splitlines()[0].split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0.0)  # idle + iowait
    total = sum(parts[:8])
    return total - idle, total


def cpu_percent(prev: tuple[float, float] | None, now: tuple[float, float] | None) -> float | None:
    """Busy % between two /proc/stat samples."""
    if prev is None or now is None:
        return None
    busy, total = now[0] - prev[0], now[1] - prev[1]
    return round(100.0 * busy / total, 1) if total > 0 else None


def parse_meminfo(text: str) -> dict | None:
    kb: dict[str, float] = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if rest.strip():
            kb[name] = float(rest.split()[0])
    if not kb.get("MemTotal") or "MemAvailable" not in kb:
        return None
    total, avail = kb["MemTotal"] / 1e6, kb["MemAvailable"] / 1e6  # kB -> GB
    return {
        "total_gb": round(total, 1),
        "used_gb": round(total - avail, 1),
        "available_share": round(avail / total, 3),
    }


class MachineReader:
    """Reads /proc (Linux). Off Linux every reading is None and the page says so."""

    def __init__(self, proc: Path = Path("/proc")) -> None:
        self.proc = proc
        self._lock = threading.Lock()
        self._prev = self._cpu_times()

    def _cpu_times(self) -> tuple[float, float] | None:
        text = _read(self.proc / "stat")
        return parse_cpu_times(text) if text else None

    def cpu_percent(self) -> float | None:
        """Busy % since the previous call (so the page's refresh rate sets the window)."""
        with self._lock:
            now = self._cpu_times()
            pct = cpu_percent(self._prev, now)
            self._prev = now
            return pct

    def memory(self) -> dict | None:
        text = _read(self.proc / "meminfo")
        return parse_meminfo(text) if text else None

    def eddy_processes(self) -> int | None:
        """eddy programs running now (one per person currently in the eddy step)."""
        if not self.proc.is_dir():
            return None
        n = 0
        for p in self.proc.iterdir():
            if p.name.isdigit():
                comm = _read(p / "comm")
                if comm and comm.strip().startswith("eddy"):
                    n += 1
        return n

    def uptime_seconds(self) -> float | None:
        text = _read(self.proc / "uptime")
        return float(text.split()[0]) if text else None


def machine_health(root: Path, reader: MachineReader) -> dict:
    disk = shutil.disk_usage(root)
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {
        "cpus": os.cpu_count(),
        "cpu_percent": reader.cpu_percent(),
        "load_1m": round(load[0], 2) if load else None,
        "memory": reader.memory(),
        "disk_total_gb": round(disk.total / 1e9, 1),
        "disk_used_gb": round(disk.used / 1e9, 1),
        "disk_used_share": round(disk.used / disk.total, 3) if disk.total else None,
        "eddy_running": reader.eddy_processes(),
        "uptime_seconds": reader.uptime_seconds(),
    }


# ---------------------------------------------------------------- progress and money


def processed_person_seconds(runs: list[list[dict]]) -> list[float]:
    """Wall time of every person a run really processed (reused outputs left out)."""
    out = []
    for events in runs:
        started: dict[str, float] = {}
        for e in events:
            if e.get("type") == "subject_start":
                started[e["subject"]] = e["t"]
            elif e.get("type") == "subject_end" and e.get("status") == "ok":
                t0 = started.get(e["subject"])
                if t0 is not None and e["t"] - t0 >= REUSED_SUBJECT_BELOW_S:
                    out.append(e["t"] - t0)
    return out


def run_hours(runs: list[list[dict]], now: float) -> float:
    """Hours the runs have been going: each from its first event to its end (or now)."""
    total = 0.0
    for events in runs:
        ts = [e["t"] for e in events if "t" in e]
        if ts:
            ended = any(e.get("type") == "run_end" for e in events)
            total += (max(ts) if ended else now) - min(ts)
    return total / 3600.0


def plan(runs: list[list[dict]], now: float, cfg: CloudConfig) -> dict:
    """Progress, finish estimates and cost: the batch running now and the whole project."""
    combined = combine_runs(runs, now) if runs else None
    latest = fold_events(runs[-1], now) if runs else None
    if combined and combined.get("runs_live", 0) > 1:
        # several runs side by side (e.g. 4 T1 work lists): follow them together
        latest = combined
    person_s = processed_person_seconds(runs)
    avg = sum(person_s) / len(person_s) if person_s else None
    jobs = (latest or {}).get("jobs") or 1
    rate = cfg.hourly_price + cfg.disk_gb * cfg.disk_price / HOURS_PER_MONTH  # USD per hour

    batch = None
    if latest and latest["run"]:
        left = latest["waiting"] + latest["running"]
        running = latest["status"] == "running"
        eta = avg * left / jobs if avg and left and running else None
        batch = {
            "run": latest["run"],
            "status": latest["status"],
            "total": latest["total"],
            "done": latest["done"],
            "failed": latest["failed"],
            "running": latest["running"],
            "waiting": latest["waiting"],
            "elapsed_seconds": latest["elapsed_seconds"],
            "eta_seconds": round(eta) if eta else None,
            "last_event_age_seconds": round(now - max(e["t"] for e in runs[-1] if "t" in e)),
        }

    done = combined["done"] if combined else 0
    left = max(0, cfg.project_people - done)
    project_eta = avg * left / jobs if avg and left else None
    hours = run_hours(runs, now)
    per_person = avg / jobs / 3600.0 * rate if avg else None
    spent = hours * rate
    remaining = per_person * left if per_person is not None else None
    return {
        "jobs": jobs,
        "avg_person_seconds": round(avg) if avg else None,
        "people_timed": len(person_s),
        "people_per_hour": round(jobs * 3600.0 / avg, 2) if avg else None,
        "batch": batch,
        "project": {
            "planned": cfg.project_people,
            "done": done,
            "failed": combined["failed"] if combined else 0,
            "left": left,
            "eta_seconds": round(project_eta) if project_eta else None,
        },
        "cost": {
            "instance": cfg.instance,
            "hourly_price": cfg.hourly_price,
            "disk_gb": round(cfg.disk_gb),
            "rate_per_hour": round(rate, 4),
            "run_hours": round(hours, 2),
            "spent": round(spent, 2),
            "per_person": round(per_person, 3) if per_person is not None else None,
            "remaining": round(remaining, 2) if remaining is not None else None,
            "projected_total": round(spent + remaining, 2) if remaining is not None else None,
            "credits": cfg.credits,
        },
    }


def warnings(state: dict) -> list[str]:
    """Plain-language problems worth looking at now."""
    out = []
    h, b, cost = state["health"], state["plan"]["batch"], state["plan"]["cost"]
    if h["disk_used_share"] is not None and h["disk_used_share"] > DISK_WARN:
        out.append(f"Disk {round(100 * h['disk_used_share'])}% full: pull results and clean up.")
    mem = h["memory"]
    if mem and mem["available_share"] < MEM_WARN:
        out.append("Memory almost full: run fewer people at once (lower jobs).")
    if b and b["status"] == "running":
        if b["last_event_age_seconds"] > STALL_AFTER_S:
            out.append(
                f"No progress for {b['last_event_age_seconds'] // 60} min: check the tmux window."
            )
        cpu = h["cpu_percent"]
        if b["running"] and cpu is not None and cpu < CPU_LOW and h["eddy_running"]:
            out.append("CPU under half busy while people run: more jobs could fit.")
    if b and b["status"] == "finished":
        out.append(
            "Batch finished: pull the results, then start the next batch or stop the machine."
        )
    if cost["projected_total"] is not None and cost["projected_total"] > cost["credits"]:
        out.append("Projected total is above your credits.")
    return out


def cloud_state(runs_dir: Path, root: Path, cfg: CloudConfig, reader: MachineReader) -> dict:
    glob = f"{cfg.pipeline}_*.jsonl"
    runs = [r for r in (read_events(p) for p in sorted(runs_dir.glob(glob))) if r]
    health = machine_health(root, reader)
    now = time.time()
    state: dict = {"now": now, "health": health, "plan": plan(runs, now, cfg)}
    up = health["uptime_seconds"]
    rate = state["plan"]["cost"]["rate_per_hour"]
    state["session"] = {
        "uptime_seconds": up,
        "cost": round(up / 3600.0 * rate, 2) if up else None,
    }
    state["warnings"] = warnings(state)
    return state
