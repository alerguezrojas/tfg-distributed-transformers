"""Queue of trainings waiting for the GPUs: entries on disk and the worker that launches them.

Pending entries are files ``jobs/queue/<seq>_<id>.json`` (the validated ``JobSpec``, who and
when); their order is the order of the names. A queue entry is not a job: when the worker takes
it, it becomes a normal job through ``runner.launch`` and the entry moves to
``jobs/queue/done/`` with the resulting ``job_id`` (or the reason why it could not be launched).
``runner`` does not know the queue: ``runner.list_jobs`` only reads folders named like a job id.

The module is named ``job_queue`` and not ``queue`` because ``src/jobs/wrap.py`` runs as a script
with this folder first on ``sys.path``: a ``queue.py`` here would hide the standard library's.

One worker at a time (``queue_worker.py``) holds an exclusive ``flock`` on ``jobs/queue/.lock``
while it lives; the kernel drops it if the process dies, so a dead worker never blocks the next.
Mutations of the entries (add, remove, move, take) share a second lock, ``.edit.lock``, so a
web server and a CLI can edit the queue at once.
"""
from __future__ import annotations

import contextlib
import getpass
import json
import os
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from src.jobs import runner
from src.jobs.spec import ROOT, JobSpec

QUEUE_DIR = "queue"
DONE_DIR = "done"
SWEEPS_DIR = "sweeps"               # what became of each value of a sweep (sweeps.py)
LOCK_FILE = ".lock"                 # held by the live worker
EDIT_LOCK_FILE = ".edit.lock"       # held while the entries are edited
PAUSED_FILE = "paused"
WORKER_LOG = "worker.log"
HISTORY_KEPT = 50                   # entries kept in done/ (the oldest are deleted)

ENTRY_ID_RE = re.compile(r"^[0-9a-f]{8}$")
_FILE_RE = re.compile(r"^(\d{15})_([0-9a-f]{8})\.json$")

LAUNCH_LOCK_FILE = ".launching.lock"
# State of a finished entry.
LAUNCHING, LAUNCHED, DISCARDED, INTERRUPTED = "launching", "launched", "discarded", "interrupted"
# State of the worker.
RUNNING, PAUSED, STOPPED = "running", "paused", "stopped"


class QueueUnavailable(RuntimeError):
    """The queue needs ``fcntl`` (file locks), which this platform lacks (Windows)."""


def _fcntl():
    """``fcntl``, imported when used so that ``paravit web`` starts on platforms without it."""
    try:
        import fcntl
    except ImportError as err:
        raise QueueUnavailable("the job queue needs fcntl (POSIX file locks), which this "
                               "platform does not have; use `train --detach` instead") from err
    return fcntl


def queue_available() -> bool:
    try:
        _fcntl()
    except QueueUnavailable:
        return False
    return True


# Fixed reasons the web translates (anything else comes from ``JobSpec.validate``/the preflight).
REASON_INTERRUPTED = "the worker ended before it launched this entry"


def queue_dir(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / QUEUE_DIR


def sweeps_dir(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / SWEEPS_DIR


def _ensure(jobs_dir: Path | None) -> Path:
    base = queue_dir(jobs_dir)
    (base / DONE_DIR).mkdir(parents=True, exist_ok=True, mode=0o700)
    return base


@contextlib.contextmanager
def _editing(jobs_dir: Path | None) -> Iterator[Path]:
    fcntl = _fcntl()
    base = _ensure(jobs_dir)
    with open(base / EDIT_LOCK_FILE, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield base


@contextlib.contextmanager
def launching(jobs_dir: Path | None = None) -> Iterator[None]:
    """Held while somebody checks that the GPU is free and starts a process on it. The web and the
    queue worker are different processes: without it both could find the same GPU free."""
    try:
        fcntl = _fcntl()
    except QueueUnavailable:         # no worker either on such a platform
        yield
        return
    with open(_ensure(jobs_dir) / LAUNCH_LOCK_FILE, "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _entries(folder: Path) -> list[dict]:
    """The entries of a folder in name order, each with its ``seq`` and the file it came from."""
    out = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return out
    for name in names:
        m = _FILE_RE.match(name)
        data = _read(folder / name) if m else None
        if data is not None and data.get("id") == m.group(2) and _sane(data):
            out.append({**data, "seq": int(m.group(1)), "file": name})
    return out


def _sane(data: dict) -> bool:
    """A hand-edited or damaged entry is left out instead of breaking every reader."""
    queued = data.get("queued")
    return (isinstance(data.get("spec"), dict) and isinstance(queued, (int, float))
            and not isinstance(queued, bool))


def _name(seq: int, entry_id: str) -> str:
    return f"{seq:015d}_{entry_id}.json"


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ── Entries ──────────────────────────────────────────────────────────────────────────────

def enqueue(spec: JobSpec, jobs_dir: Path | None = None, source: str = "cli") -> dict:
    """Validate ``spec`` and add it at the end. Raises ``ValueError`` listing the problems."""
    return enqueue_all([spec], jobs_dir, source)[0]


def enqueue_all(specs: list[JobSpec], jobs_dir: Path | None = None, source: str = "cli",
                sweep: dict | None = None) -> list[dict]:
    """Add them at the end, together and in order; none if one is not valid. ``sweep`` (``id``, ``key``
    and a value per spec) says that they are the same training with one setting changed."""
    problems = [p for spec in specs for p in spec.validate()]
    if problems:
        raise ValueError("; ".join(problems))
    with _editing(jobs_dir) as base:
        last = max([e["seq"] for e in _entries(base)] + [e["seq"] for e in _entries(base / DONE_DIR)],
                   default=0)
        seq = max(last + 1, int(time.time() * 1000))
        entries = [{"id": secrets.token_hex(4), "spec": spec.to_dict(), "user": getpass.getuser(),
                    "queued": time.time(), "source": source} for spec in specs]
        files = [(base / _name(seq + i, entry["id"]), entry) for i, entry in enumerate(entries)]
        if sweep:
            for entry, value in zip(entries, sweep["values"]):
                entry["sweep"] = {"id": sweep["id"], "key": sweep["key"], "value": value}
            folder = sweeps_dir(jobs_dir)
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            files.insert(0, (folder / f"{sweep['id']}.json", {
                "id": sweep["id"], "key": sweep["key"], "created": time.time(), "user": getpass.getuser(),
                "source": source, "spec": entries[0]["spec"],
                "items": [{"value": v, "entry_id": e["id"]} for v, e in zip(sweep["values"], entries)]}))
        try:
            for path, data in files:
                _write(path, data)
        except OSError:                                  # a full disk: all of them or none
            for path, _ in files:
                path.unlink(missing_ok=True)
                path.with_name(path.name + ".tmp").unlink(missing_ok=True)
            raise
    return [{**entry, "seq": seq + i} for i, entry in enumerate(entries)]


def _tell_sweep(base: Path, entry: dict, **result) -> None:
    """Write in the file of its sweep, if it has one, how an entry ended (the history is trimmed).
    With the edit lock held. A failed write is let go: the queue has to go on, and ``sweeps`` also
    looks in the history."""
    sweep = entry.get("sweep")
    if not isinstance(sweep, dict) or not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{4}", str(sweep.get("id"))):
        return
    path = base.parent / SWEEPS_DIR / f"{sweep['id']}.json"
    data = _read(path)
    items = data.get("items") if data else None
    if not isinstance(items, list):
        return
    for item in items:
        if isinstance(item, dict) and item.get("entry_id") == entry["id"]:
            item.update({k: v for k, v in result.items() if v is not None})
    try:
        _write(path, data)
    except OSError as err:
        print(f"{path.name}: not updated ({err})", flush=True)


def pending(jobs_dir: Path | None = None) -> list[dict]:
    """The entries waiting, first to launch first."""
    return _entries(queue_dir(jobs_dir))


def history(jobs_dir: Path | None = None, limit: int = 10) -> list[dict]:
    """The entries already taken by the worker, the latest first."""
    return _entries(queue_dir(jobs_dir) / DONE_DIR)[::-1][:limit]


def remove(entry_id: str, jobs_dir: Path | None = None) -> bool:
    """Delete a pending entry. False if it is not there (never launched, or already taken)."""
    if not ENTRY_ID_RE.fullmatch(entry_id):
        return False
    with _editing(jobs_dir) as base:
        for e in _entries(base):
            if e["id"] == entry_id:
                (base / e["file"]).unlink(missing_ok=True)
                return True
    return False


def move(entry_id: str, direction: str, jobs_dir: Path | None = None) -> bool:
    """Swap a pending entry with its neighbour (``up`` = earlier). False if it is not there or
    it is already at that end."""
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    with _editing(jobs_dir) as base:
        items = _entries(base)
        ids = [e["id"] for e in items]
        if entry_id not in ids:
            return False
        i = ids.index(entry_id)
        j = i - 1 if direction == "up" else i + 1
        if not 0 <= j < len(items):
            return False
        a, b = items[i], items[j]
        tmp = base / (a["file"] + ".swap")
        os.replace(base / a["file"], tmp)                 # three renames: nobody sees two equal names
        os.replace(base / b["file"], base / _name(a["seq"], b["id"]))
        os.replace(tmp, base / _name(b["seq"], a["id"]))
    return True


def claim_next(jobs_dir: Path | None = None, expect: str | None = None) -> dict | None:
    """Take the first pending entry (``None`` if the first is no longer ``expect``): it moves to ``done/`` as ``launching`` BEFORE it is launched,
    so a worker that dies in between never launches it twice (it stays there, ``interrupted``)."""
    with _editing(jobs_dir) as base:
        items = _entries(base)
        if not items:
            return None
        first = items[0]
        if expect is not None and first["id"] != expect:
            return None                                   # removed or moved since it was looked at
        data = {k: v for k, v in first.items() if k not in ("seq", "file")}
        data.update(state=LAUNCHING, taken=time.time())
        _write(base / DONE_DIR / first["file"], data)
        (base / first["file"]).unlink(missing_ok=True)
        _trim(base / DONE_DIR)
    return {**data, "seq": first["seq"]}


def finish(entry: dict, job_id: str | None = None, reason: str | None = None,
           jobs_dir: Path | None = None) -> None:
    """Record how a claimed entry ended: launched as ``job_id``, or discarded for ``reason``."""
    path = queue_dir(jobs_dir) / DONE_DIR / _name(entry["seq"], entry["id"])
    data = _read(path) or {k: v for k, v in entry.items() if k != "seq"}
    data.update(state=LAUNCHED if job_id else DISCARDED, job_id=job_id, reason=reason,
                finished=time.time())
    _write(path, data)
    if "sweep" in data:
        with _editing(jobs_dir) as base:
            _tell_sweep(base, data, state=data["state"], job_id=job_id, reason=reason)


def mark_interrupted(jobs_dir: Path | None = None) -> int:
    """Entries left ``launching`` by a worker that died: they are ``interrupted`` (not retried)."""
    n = 0
    with _editing(jobs_dir) as base:
        for e in _entries(base / DONE_DIR):
            if e.get("state") == LAUNCHING:
                data = {k: v for k, v in e.items() if k not in ("seq", "file")}
                data.update(state=INTERRUPTED, finished=time.time(),
                            reason=REASON_INTERRUPTED)
                _write(base / DONE_DIR / e["file"], data)
                _tell_sweep(base, data, state=INTERRUPTED, reason=REASON_INTERRUPTED)
                n += 1
    return n


def _trim(done: Path) -> None:
    for e in _entries(done)[:-HISTORY_KEPT]:
        (done / e["file"]).unlink(missing_ok=True)


# ── Pause ────────────────────────────────────────────────────────────────────────────────

def is_paused(jobs_dir: Path | None = None) -> bool:
    return (queue_dir(jobs_dir) / PAUSED_FILE).exists()


def pause(jobs_dir: Path | None = None) -> None:
    """Stop launching new entries (the job that runs is not touched)."""
    (_ensure(jobs_dir) / PAUSED_FILE).touch()


def resume(jobs_dir: Path | None = None) -> None:
    (queue_dir(jobs_dir) / PAUSED_FILE).unlink(missing_ok=True)


# ── The worker's process ─────────────────────────────────────────────────────────────────

def acquire_worker_lock(jobs_dir: Path | None = None):
    """Take the single-worker lock; the open file (keep it open) or ``None`` if one is alive."""
    fcntl = _fcntl()
    f = open(_ensure(jobs_dir) / LOCK_FILE, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def worker_alive(jobs_dir: Path | None = None) -> bool:
    """A reader (the web in read-only mode too) never creates files: no lock file, no worker."""
    if not queue_available() or not (queue_dir(jobs_dir) / LOCK_FILE).exists():
        return False
    lock = acquire_worker_lock(jobs_dir)
    if lock is None:
        return True
    lock.close()                                          # closing releases it
    return False


def worker_state(jobs_dir: Path | None = None) -> str:
    if is_paused(jobs_dir):
        return PAUSED
    return RUNNING if worker_alive(jobs_dir) else STOPPED


def ensure_worker(jobs_dir: Path | None = None, spawn=subprocess.Popen) -> bool:
    """Start the worker if none is alive and the queue is not paused. True if it was started.
    Two callers may both start one: the second finds the lock taken and exits at once."""
    if not queue_available() or is_paused(jobs_dir) or worker_alive(jobs_dir):
        return False
    base = _ensure(jobs_dir)
    fd = os.open(base / WORKER_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        spawn([sys.executable, "-m", "src.jobs.queue_worker", "--jobs-dir", str(base.parent)],
              cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL, stdout=fd,
              stderr=subprocess.STDOUT)
    finally:
        os.close(fd)
    return True
