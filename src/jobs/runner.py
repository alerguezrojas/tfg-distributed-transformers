"""Start, inspect and stop training processes that outlive whoever launched them.

Each job is a folder ``jobs/<id>/`` with ``job.json`` (who/what/when), ``output.log`` (stdout and
stderr) and, once it ends, ``exit.json`` (written by :mod:`src.jobs.wrap`). The process runs in its
own session (``start_new_session``), so closing the terminal or the web does not kill it.
"""
from __future__ import annotations

import getpass
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from src.jobs.spec import ROOT, JobSpec
from src.jobs.wrap import EXIT_FILE, write_exit

JOBS_DIR = ROOT / "jobs"
JOB_FILE = "job.json"
LOG_FILE = "output.log"

RUNNING, FINISHED, FAILED, UNKNOWN = "running", "finished", "failed", "unknown"
_STAMP_FORMAT = "%d%m%Y_%H%M%S"
_STAMP_RE = r"(\d{8}_\d{6})"
_RUN_JSON_RE = re.compile(r"run_" + _STAMP_RE + r"\.json$")
_LOG_STAMP_RE = re.compile(r"(?:run|train)_" + _STAMP_RE + r"\.(?:json|log)")
_POLL_S = 0.1


@dataclass
class JobRecord:
    id: str
    command: list[str]
    pid: int
    pgid: int
    gpus: list[int]
    started: float
    user: str
    git: str | None
    spec: dict
    run_stamp: str | None = None
    extra: dict = field(default_factory=dict)


# ── Files ────────────────────────────────────────────────────────────────────────────────

def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def job_dir(job_id: str, jobs_dir: Path | None = None) -> Path:
    if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{4}", job_id):    # an id, never a path
        raise ValueError(f"'{job_id}' is not a job id")
    return Path(jobs_dir or JOBS_DIR) / job_id


def load(job_id: str, jobs_dir: Path | None = None) -> JobRecord | None:
    data = _read_json(job_dir(job_id, jobs_dir) / JOB_FILE)
    if data is None:
        return None
    known = JobRecord.__dataclass_fields__
    return JobRecord(**{k: v for k, v in data.items() if k in known})


def _git_version() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                             capture_output=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def _portable(cmd: list[str]) -> list[str]:
    """The command as stored: the interpreter's absolute path (machine specific) becomes ``python``."""
    return ["python" if part == sys.executable else part for part in cmd]


# ── Launch ───────────────────────────────────────────────────────────────────────────────

def launch(spec: JobSpec, jobs_dir: Path | None = None) -> JobRecord:
    """Validate ``spec`` and start it detached. Raises ``ValueError`` listing the problems."""
    problems = spec.validate()
    if problems:
        raise ValueError("; ".join(problems))
    argv = spec.command()
    base = Path(jobs_dir or JOBS_DIR)
    started = datetime.now()
    job_id = f"{started.strftime(_STAMP_FORMAT)}_{secrets.token_hex(2)}"
    folder = base / job_id
    folder.mkdir(parents=True)
    env = dict(os.environ)
    if spec.gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in spec.gpus)
    wrapped = [sys.executable, "-m", "src.jobs.wrap", str(folder), "--", *argv]
    with open(folder / LOG_FILE, "ab") as log:
        proc = subprocess.Popen(wrapped, cwd=ROOT, start_new_session=True, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    record = JobRecord(id=job_id, command=_portable(argv), pid=proc.pid, pgid=proc.pid,
                       gpus=list(spec.gpus), started=started.timestamp(),
                       user=getpass.getuser(), git=_git_version(), spec=spec.to_dict())
    _write_json(folder / JOB_FILE, asdict(record))
    return record


# ── Status ───────────────────────────────────────────────────────────────────────────────

def _is_zombie(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[:1] == ["Z"]


def _alive(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)                  # reap it if it is our own child
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return not _is_zombie(pid)


def exit_info(job_id: str, jobs_dir: Path | None = None) -> dict | None:
    return _read_json(job_dir(job_id, jobs_dir) / EXIT_FILE)


def status(job_id: str, jobs_dir: Path | None = None) -> str:
    """running | finished (exit 0) | failed (exit != 0) | unknown (gone without an exit code)."""
    record = load(job_id, jobs_dir)
    if record is None:
        return UNKNOWN
    done = exit_info(job_id, jobs_dir)
    if done is not None:
        return FINISHED if done.get("exit_code") == 0 else FAILED
    return RUNNING if _alive(record.pid) else UNKNOWN


def list_jobs(jobs_dir: Path | None = None) -> list[dict]:
    """Every job, newest first: its record plus ``status`` and ``exit_code``."""
    base = Path(jobs_dir or JOBS_DIR)
    if not base.is_dir():
        return []
    out = []
    for folder in sorted(base.iterdir(), reverse=True):
        try:
            record = load(folder.name, base)
        except ValueError:
            continue
        if record is None:
            continue
        done = exit_info(folder.name, base) or {}
        out.append({**asdict(record), "status": status(folder.name, base),
                    "exit_code": done.get("exit_code")})
    return out


# ── Stop ─────────────────────────────────────────────────────────────────────────────────

def _signal_group(pgid: int, sig: int) -> None:
    if pgid <= 1 or pgid == os.getpgrp():             # never our own group, never init
        raise ValueError(f"refusing to signal process group {pgid}")
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _wait_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(_POLL_S)
    return not _alive(pid)


def stop(job_id: str, timeout: float = 10, jobs_dir: Path | None = None) -> str:
    """SIGTERM to the job's process group, SIGKILL after ``timeout`` s. Returns the new status."""
    record = load(job_id, jobs_dir)
    if record is None:
        raise ValueError(f"no job '{job_id}'")
    if status(job_id, jobs_dir) != RUNNING:
        return status(job_id, jobs_dir)
    _signal_group(record.pgid, signal.SIGTERM)
    if not _wait_gone(record.pid, timeout):
        _signal_group(record.pgid, signal.SIGKILL)
        _wait_gone(record.pid, timeout)
    folder = job_dir(job_id, jobs_dir)
    if exit_info(job_id, jobs_dir) is None:           # the wrapper died with the group
        write_exit(folder, -signal.SIGKILL, stopped=True)
    return status(job_id, jobs_dir)


# ── Link with the run ────────────────────────────────────────────────────────────────────

def _claimed(jobs_dir: Path | None) -> set[str]:
    return {j["run_stamp"] for j in list_jobs(jobs_dir) if j.get("run_stamp")}


def _stamp_time(stamp: str) -> float | None:
    try:
        return datetime.strptime(stamp, _STAMP_FORMAT).timestamp()
    except ValueError:                                # an older naming (YYYYMMDD_...)
        return None


def attach_run(job_id: str, jobs_dir: Path | None = None,
               logs_dir: Path | None = None) -> str | None:
    """Best effort: find the run's stamp and save it in ``job.json`` as ``run_stamp``.

    First the log of the job (it names ``run_<stamp>.json`` / ``train_<stamp>.log``); if not
    there, the oldest ``run_*.json`` under ``logs/`` stamped after the job started and not
    claimed by another job. Returns the stamp or ``None`` (not there yet: ask again later).
    """
    record = load(job_id, jobs_dir)
    if record is None:
        return None
    if record.run_stamp:
        return record.run_stamp
    logs = Path(logs_dir or ROOT / "logs")
    stamp = _stamp_from_output(job_dir(job_id, jobs_dir) / LOG_FILE, logs) \
        or _stamp_from_logs(record, logs, _claimed(jobs_dir) - {record.run_stamp})
    if stamp:
        data = asdict(record)
        data["run_stamp"] = stamp
        _write_json(job_dir(job_id, jobs_dir) / JOB_FILE, data)
    return stamp


def _stamp_from_output(output: Path, logs: Path) -> str | None:
    try:
        text = output.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for stamp in _LOG_STAMP_RE.findall(text):
        if any(logs.rglob(f"run_{stamp}.json")):
            return stamp
    return None


def _stamp_from_logs(record: JobRecord, logs: Path, claimed: set[str]) -> str | None:
    found = []
    for path in logs.rglob("run_*.json"):
        match = _RUN_JSON_RE.search(path.name)
        if match and match.group(1) not in claimed:
            when = _stamp_time(match.group(1))
            if when is not None and when >= int(record.started):
                found.append((when, match.group(1)))
    return min(found)[1] if found else None
