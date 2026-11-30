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
import time
from pathlib import Path

EXIT_FILE = "exit.json"


def write_exit(jobdir: Path, code: int, **extra) -> None:
    """Atomic ``exit.json`` (first writer wins: ``stop`` may have written it after a SIGKILL)."""
    target = Path(jobdir) / EXIT_FILE
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"exit_code": code, "ended": time.time(), **extra}),
                   encoding="utf-8")
    os.replace(tmp, target)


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
