"""Start, inspect and stop training processes that outlive whoever launched them.

Each job is a folder ``jobs/<id>/`` with ``job.json`` (who/what/when), ``output.log`` (stdout and
stderr) and, once it ends, ``exit.json`` (written by :mod:`src.jobs.wrap`). The process runs in its
own session (``start_new_session``), so closing the terminal or the web does not kill it.

A PID alone does not identify a process (it can be reused), so ``job.json`` keeps the boot id and
the start time of the wrapper; a process is only considered alive, and only signalled, when both
match. Where ``/proc`` does not exist nothing is ever signalled and the state is ``unknown``.
The job's processes are also found by the ``PARAVIT_JOB_ID`` variable they inherit, which reaches
the DDP workers that torchrun puts in their own sessions.
"""
from __future__ import annotations

import getpass
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.jobs.spec import ROOT, JobSpec, gpu_env
from src.jobs.wrap import EXIT_FILE, JOB_FILE, JOB_ID_RE, write_exit
from src.training.strategies import get_strategy

JOBS_DIR = ROOT / "jobs"
LOGS_DIR = ROOT / "logs"
LOG_FILE = "output.log"
JOB_ENV = "PARAVIT_JOB_ID"

RUNNING, FINISHED, FAILED, UNKNOWN = "running", "finished", "failed", "unknown"
_STAMP_FORMAT = "%d%m%Y_%H%M%S"
_POLL_S = 0.1
_STOP_TIMEOUT_S = 10
_STOP_TIMEOUT_TORCHRUN_S = 35          # torchrun waits up to 30 s to close its workers
_PROC = Path("/proc")
_ID_RE = JOB_ID_RE

# Popen objects of the jobs started by THIS process: only those are ever waited on (reaping a
# child that is not ours would steal the exit code of someone else's subprocess).
_CHILDREN: dict[int, subprocess.Popen] = {}
_REAP_WAIT_S = 0.5     # how long a status read waits for a job that wrote exit.json to end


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
    boot_id: str | None = None
    starttime: int | None = None
    state: str = "started"             # "starting" until the process exists
    extra: dict = field(default_factory=dict)


# ── Files ────────────────────────────────────────────────────────────────────────────────

def _write_json(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def job_dir(job_id: str, jobs_dir: Path | None = None) -> Path:
    if not _ID_RE.fullmatch(job_id):                  # an id, never a path
        raise ValueError(f"'{job_id}' is not a job id")
    # Second barrier: the resolved folder must stay inside the jobs folder (also rules out a
    # job folder that is a symlink pointing elsewhere).
    base = os.path.realpath(jobs_dir or JOBS_DIR)
    path = os.path.realpath(os.path.join(base, job_id))
    if not path.startswith(base + os.sep):
        raise ValueError(f"'{job_id}' is not inside the jobs folder")
    return Path(path)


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


# ── Process identity (/proc) ─────────────────────────────────────────────────────────────

def boot_id() -> str | None:
    try:
        return (_PROC / "sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def _stat_fields(pid: int) -> list[str] | None:
    """Fields 3.. of ``/proc/<pid>/stat`` (the comm, which may hold parentheses, is skipped)."""
    try:
        text = (_PROC / str(pid) / "stat").read_text()
    except OSError:
        return None
    return text.rsplit(")", 1)[-1].split()


def start_time(pid: int) -> int | None:
    """Field 22 of ``/proc/<pid>/stat``: start time in clock ticks since boot."""
    fields = _stat_fields(pid)
    try:
        return int(fields[19]) if fields else None
    except (IndexError, ValueError):
        return None


def _is_zombie(pid: int) -> bool:
    fields = _stat_fields(pid)
    return bool(fields) and fields[0] == "Z"


def _ppid(pid: int) -> int | None:
    fields = _stat_fields(pid)
    try:
        return int(fields[1]) if fields else None
    except (IndexError, ValueError):
        return None


def _verified(record: JobRecord) -> bool:
    """The wrapper's PID still is the process we started (same boot, same start time)."""
    if not record.pid or record.boot_id is None or record.starttime is None:
        return False
    return boot_id() == record.boot_id and start_time(record.pid) == record.starttime


def _reap(pid: int, wait_s: float = 0.0) -> bool:
    """Poll our own Popen for ``pid``; once it ended, drop it from the registry (True).

    ``wait_s`` > 0 waits that long for it to end: the job writes ``exit.json`` just before it
    exits, so a status read in between sees it finished while the process is still closing."""
    child = _CHILDREN.get(pid)
    if child is None:
        return False
    try:
        ended = child.wait(timeout=wait_s) if wait_s > 0 else child.poll()
    except subprocess.TimeoutExpired:
        ended = None
    if ended is not None:
        del _CHILDREN[pid]
        return True
    return False


def _alive(record: JobRecord) -> bool:
    if _reap(record.pid):                                   # ours and already ended
        return False
    return _verified(record) and not _is_zombie(record.pid)


def _env_has_job(pid: int, job_id: str) -> bool:
    try:
        raw = (_PROC / str(pid) / "environ").read_bytes()
    except OSError:
        return False
    return f"{JOB_ENV}={job_id}".encode() in raw.split(b"\0")


def job_processes(job_id: str) -> dict[int, int]:
    """``{pid: start_time}`` of the live processes that carry this job's ``PARAVIT_JOB_ID``."""
    found = {}
    try:
        names = os.listdir(_PROC)
    except OSError:
        return found
    for name in names:
        if name.isdigit() and not _is_zombie(int(name)) and _env_has_job(int(name), job_id):
            started = start_time(int(name))
            if started is not None:
                found[int(name)] = started
    return found


def _descendants(root: int) -> dict[int, int]:
    """``{pid: start_time}`` of the live descendants of ``root`` (by parent PID)."""
    children: dict[int, list[int]] = {}
    try:
        names = os.listdir(_PROC)
    except OSError:
        return {}
    for name in names:
        if name.isdigit():
            parent = _ppid(int(name))
            if parent is not None:
                children.setdefault(parent, []).append(int(name))
    found, todo = {}, [root]
    while todo:
        for pid in children.get(todo.pop(), ()):
            started = start_time(pid)
            if started is not None and not _is_zombie(pid):
                found[pid] = started
                todo.append(pid)
    return found


# ── Launch ───────────────────────────────────────────────────────────────────────────────

def launch(spec: JobSpec, jobs_dir: Path | None = None) -> JobRecord:
    """Validate ``spec`` and start it detached. Raises ``ValueError`` listing the problems."""
    problems = spec.validate()
    if problems:
        raise ValueError("; ".join(problems))
    return start(spec.command(), spec.to_dict(), spec.gpus, jobs_dir)


def start(argv: list[str] | Callable[[Path], list[str]], spec: dict, gpus=(),
          jobs_dir: Path | None = None) -> JobRecord:
    """Run ``argv`` detached, in a job folder of its own. The caller has validated it; ``spec`` is
    what ``job.json`` keeps of the request. An ``argv`` that writes into its job folder is given as
    a function of that folder."""
    base = Path(jobs_dir or JOBS_DIR)
    started = datetime.now()
    job_id = f"{started.strftime(_STAMP_FORMAT)}_{secrets.token_hex(2)}"
    folder = base / job_id
    folder.mkdir(parents=True, mode=0o700)
    if callable(argv):
        argv = argv(folder.resolve())
    record = JobRecord(id=job_id, command=_portable(argv), pid=0, pgid=0,
                       gpus=list(gpus), started=started.timestamp(),
                       user=getpass.getuser(), git=_git_version(), spec=spec,
                       state="starting")
    _write_json(folder / JOB_FILE, asdict(record))
    env = {**os.environ, **gpu_env(gpus), JOB_ENV: job_id}
    # The wrapper takes no arguments: it runs from the job folder and reads its job.json.
    wrapped = [sys.executable, str(ROOT / "src" / "jobs" / "wrap.py")]
    fd = os.open(folder / LOG_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        proc = subprocess.Popen(wrapped, cwd=folder, start_new_session=True, env=env,
                                stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT)
    except OSError:
        write_exit(folder, 127, stopped=False)
        raise
    finally:
        os.close(fd)
    _CHILDREN[proc.pid] = proc
    record.pid = record.pgid = proc.pid
    record.boot_id, record.starttime = boot_id(), start_time(proc.pid)
    record.state = "started"
    _write_json(folder / JOB_FILE, asdict(record))
    return record


# ── Status ───────────────────────────────────────────────────────────────────────────────

def exit_info(job_id: str, jobs_dir: Path | None = None) -> dict | None:
    return _read_json(job_dir(job_id, jobs_dir) / EXIT_FILE)


def _exit_status(done: dict) -> str:
    return FINISHED if done.get("exit_code") == 0 else FAILED


def status(job_id: str, jobs_dir: Path | None = None) -> str:
    """running | finished (exit 0) | failed (exit != 0) | unknown (gone without an exit code)."""
    record = load(job_id, jobs_dir)
    if record is None:
        return UNKNOWN
    _reap(record.pid)
    done = exit_info(job_id, jobs_dir)
    if done is None and _alive(record):
        return RUNNING
    done = done or exit_info(job_id, jobs_dir)        # it may have ended between the two reads
    if done is not None:
        _reap(record.pid, wait_s=_REAP_WAIT_S)       # exit.json comes just before the exit
    return _exit_status(done) if done is not None else UNKNOWN


def list_jobs(jobs_dir: Path | None = None) -> list[dict]:
    """Every job, newest first: its record plus ``status`` and ``exit_code``."""
    base = Path(jobs_dir or JOBS_DIR)
    if not base.is_dir():
        return []
    # By when they started: the ids begin with the day of the month, so their names do not sort.
    records = [r for f in base.iterdir() if _ID_RE.fullmatch(f.name) and (r := load(f.name, base))]
    out = []
    for record in sorted(records, key=lambda r: (r.started, r.id), reverse=True):
        done = exit_info(record.id, base) or {}
        out.append({**asdict(record), "status": status(record.id, base),
                    "exit_code": done.get("exit_code")})
    return out


def tail(job_id: str, lines: int = 50, jobs_dir: Path | None = None) -> str | None:
    """The last ``lines`` lines of ``output.log`` (0 = all), read from the end of the file."""
    path = job_dir(job_id, jobs_dir) / LOG_FILE
    try:
        with open(path, "rb") as f:
            if not lines:
                return f.read().decode("utf-8", errors="replace")
            f.seek(0, os.SEEK_END)
            pos, data = f.tell(), b""
            while pos > 0 and data.count(b"\n") <= lines:
                step = min(8192, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
    except OSError:
        return None
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


# ── Stop ─────────────────────────────────────────────────────────────────────────────────

def _signal(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _signal_group(pgid: int, sig: int) -> None:
    if pgid <= 1 or pgid == os.getpgrp():             # never our own group, never init
        raise ValueError(f"refusing to signal process group {pgid}")
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _still_there(targets: dict[int, int]) -> dict[int, int]:
    """The targets whose PID still has the same start time (a reused PID does not count)."""
    return {pid: t for pid, t in targets.items()
            if start_time(pid) == t and not _is_zombie(pid)}


def _wait_gone(targets: dict[int, int], timeout: float) -> dict[int, int]:
    deadline = time.monotonic() + timeout
    left = _still_there(targets)
    while left and time.monotonic() < deadline:
        time.sleep(_POLL_S)
        left = _still_there(left)
    return left


def default_stop_timeout(record: JobRecord) -> float:
    try:
        torchrun = get_strategy(record.spec.get("strategy", "single")).torchrun
    except ValueError:
        torchrun = False
    return _STOP_TIMEOUT_TORCHRUN_S if torchrun else _STOP_TIMEOUT_S


def _caller_ancestry() -> tuple[set[int], int]:
    """PIDs of the calling process and its ancestors, and its session id (never stopped)."""
    chain, pid = set(), os.getpid()
    while pid and pid not in chain:
        chain.add(pid)
        pid = _ppid(pid) or 0
    return chain, os.getsid(0)


def _targets(record: JobRecord) -> dict[int, int]:
    """The job's processes: the verified wrapper and its descendants, plus the ones that carry
    its ``PARAVIT_JOB_ID`` AND hang from the job (same session as the wrapper, orphaned to
    init, or children of an accepted process: DDP workers, leftovers of a dead wrapper).
    Never the caller, its ancestors or its session."""
    tagged = job_processes(record.id)
    found = {}
    if _verified(record):
        found.update(_descendants(record.pid))
        if not _is_zombie(record.pid):
            found[record.pid] = record.starttime
    grew = True
    while grew:
        grew = False
        for pid, started in tagged.items():
            if pid not in found and _hangs_from_job(pid, record, found):
                found[pid] = started
                grew = True
    chain, own_session = _caller_ancestry()
    return {p: t for p, t in found.items() if p not in chain and _sid(p) != own_session}


def _sid(pid: int) -> int | None:
    try:
        return os.getsid(pid)
    except OSError:
        return None


def _hangs_from_job(pid: int, record: JobRecord, accepted: dict[int, int]) -> bool:
    parent = _ppid(pid)
    return parent == 1 or parent in accepted or _sid(pid) == record.pid


def stop(job_id: str, timeout: float | None = None, jobs_dir: Path | None = None) -> str:
    """SIGTERM to the job's process group, then SIGKILL to what survives after ``timeout`` s
    (default 10 s, 35 s for torchrun strategies). Reaches the DDP workers too. Returns the status."""
    record = load(job_id, jobs_dir)
    if record is None:
        raise ValueError(f"no job '{job_id}'")
    wait = default_stop_timeout(record) if timeout is None else timeout
    if status(job_id, jobs_dir) in (FINISHED, FAILED):      # nothing of it runs: sweep nothing
        return status(job_id, jobs_dir)
    targets = _targets(record)
    if not targets:
        return status(job_id, jobs_dir)
    if _verified(record):
        _signal_group(record.pgid, signal.SIGTERM)
    for pid, started in targets.items():              # workers live in their own sessions
        if start_time(pid) == started:
            _signal(pid, signal.SIGTERM)
    for pid, started in _wait_gone(targets, wait).items():
        if start_time(pid) == started:
            _signal(pid, signal.SIGKILL)
    _wait_gone(targets, wait)
    write_exit(job_dir(job_id, jobs_dir), -signal.SIGKILL, stopped=True)   # no-op if it exists
    return status(job_id, jobs_dir)


# ── Link with the run ────────────────────────────────────────────────────────────────────

def attach_run(job_id: str, jobs_dir: Path | None = None,
               logs_dir: Path | None = None) -> str | None:
    """Best effort: save the run's stamp in ``job.json`` as ``run_stamp``.

    Only an exact match counts: the run's manifest (``run_<stamp>.json``) records the
    ``job_id`` it was launched from (``PARAVIT_JOB_ID``). Nothing is guessed: with no manifest
    carrying this id, nothing is saved and ``None`` is returned (ask again later).
    """
    record = load(job_id, jobs_dir)
    if record is None:
        return None
    if record.run_stamp:
        return record.run_stamp
    stamp = _find_manifest(record, Path(logs_dir or LOGS_DIR))
    if stamp:
        record.run_stamp = stamp
        _write_json(job_dir(job_id, jobs_dir) / JOB_FILE, asdict(record))
    return stamp


def _find_manifest(record: JobRecord, logs: Path) -> str | None:
    for path in logs.rglob("run_*.json"):
        try:
            if path.stat().st_mtime < record.started - 5:
                continue
        except OSError:
            continue
        data = _read_json(path)
        if data and data.get("job_id") == record.id:
            return str(data.get("run_id") or path.stem.removeprefix("run_"))
    return None
