"""Wrapper run as the job's process-group leader: ``python -m src.jobs.wrap <jobdir> -- <argv>``.

It runs the training, waits for it and writes ``exit.json`` (code and time), so the final state of a
job does not depend on whoever launched it (a CLI that already returned, a web session that closed).
SIGTERM sent to the whole group (``stop``) is left to the child; the wrapper just survives long
enough to record how it ended.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EXIT_FILE = "exit.json"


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


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--":
        print("usage: python -m src.jobs.wrap <jobdir> -- <command...>", file=sys.stderr)
        return 2
    jobdir, cmd = Path(argv[0]), argv[2:]
    stopped = []
    signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))   # the child gets it too
    try:
        code = subprocess.run(cmd).returncode
    except OSError as err:
        print(f"could not start the command: {err}", file=sys.stderr)
        code = 127
    write_exit(jobdir, code, stopped=bool(stopped))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
