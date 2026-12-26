"""Lo que un run terminado no guardó, sacado de sus pesos: ``scripts/inspect_run.py`` pedido desde la web,
como proceso aparte (``aside``) y en su carpeta, ``jobs/inspections/<id>/``."""
from __future__ import annotations

import sys
from pathlib import Path

from src.jobs import aside, preflight, runner

Busy = aside.Busy
_KIND = aside.Kind(preflight.INSPECTIONS, "run_id", "Validación")


def latest(run_id: str, jobs_dir: Path | None = None) -> aside.Attempt | None:
    return _KIND.latest(run_id, jobs_dir)


def command(run_id: str, root: Path, device: str) -> list[str]:
    return [sys.executable, "-u", str(runner.ROOT / "scripts" / "inspect_run.py"), run_id, "--root",
            str(Path(root).resolve()), "--device", device]


def start(run_id: str, root: Path, jobs_dir: Path | None = None) -> str:
    """The caller has found ``run_id`` among the runs."""
    return _KIND.start(run_id, lambda device: command(run_id, root, device), jobs_dir)
