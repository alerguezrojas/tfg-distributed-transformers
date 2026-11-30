"""Wrapper run as the job's process-group leader: ``python -m src.jobs.wrap <jobdir>``.

It runs the command the launcher recorded in ``<jobdir>/job.json`` (never one taken from its own
arguments: the only argument is the job folder, and it must look like one), waits for it and
writes ``exit.json`` (code and time), so the final state of a job does not depend on whoever
launched it (a CLI that already returned, a web session that closed).
SIGTERM sent to the whole group (``stop``) is left to the child; the wrapper just survives long
enough to record how it ended.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EXIT_FILE = "exit.json"
JOB_FILE = "job.json"
#: A job id (``DDMMYYYY_HHMMSS_xxxx``), never a path.
JOB_ID_RE = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9a-f]{4}")


def write_exit(jobdir: Path, code: int, **extra) -> bool:
    """Write ``exit.json`` atomically; the first writer wins (``os.link`` fails if it exists), so
    a later ``stop`` cannot overwrite the code the wrapper recorded. Without hard links
    (some file systems) it falls back to ``O_EXCL``. Returns whether it wrote."""
    target = Path(jobdir) / EXIT_FILE
    payload = json.dumps({"exit_code": code, "ended": time.time(), **extra})
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".exit-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        try:
            os.link(tmp, target)
        except FileExistsError:
            return False
        except OSError:
            return _write_exclusive(target, payload)
        return True
    finally:
        os.unlink(tmp)


def _write_exclusive(target: Path, payload: str) -> bool:
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(payload)
    return True


def job_folder(arg: str) -> Path | None:
    """The job folder named by ``arg``, resolved, or ``None`` if it is not one: its name must be a
    job id and it must hold the ``job.json`` the launcher wrote."""
    folder = Path(os.path.realpath(arg))
    if not JOB_ID_RE.fullmatch(folder.name) or not (folder / JOB_FILE).is_file():
        return None
    return folder


def recorded_command(folder: Path) -> list[str]:
    """The command stored in ``job.json`` (portable form: ``python`` is this interpreter).
    Raises ``ValueError`` if it is missing or not a list of strings."""
    record = json.loads((folder / JOB_FILE).read_text(encoding="utf-8"))
    cmd = record.get("command") if isinstance(record, dict) else None
    if not isinstance(cmd, list) or not cmd or not all(isinstance(p, str) for p in cmd):
        raise ValueError("job.json has no command")
    return [sys.executable if part == "python" else part for part in cmd]


def main(argv: list[str]) -> int:
    folder = job_folder(argv[0]) if len(argv) == 1 else None
    if folder is None:
        print("usage: python -m src.jobs.wrap <jobdir> (a job folder with its job.json)",
              file=sys.stderr)
        return 2
    try:
        cmd = recorded_command(folder)
    except (OSError, ValueError) as err:
        print(f"could not read the job's command: {err}", file=sys.stderr)
        return 2
    stopped = []
    signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))   # the child gets it too
    try:
        code = subprocess.run(cmd).returncode
    except OSError as err:
        print(f"could not start the command: {err}", file=sys.stderr)
        code = 127
    write_exit(folder, code, stopped=bool(stopped))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
