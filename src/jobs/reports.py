"""Informes HTML pedidos desde la web: ``paravit report`` como proceso aparte, con la misma
maquinaria que los entrenamientos (``runner``) y en su carpeta, ``jobs/reports/<id>/``.

Construir un informe tarda y usa mucha memoria, así que nunca se hace dentro del servidor y solo se
genera uno a la vez. No toca la GPU: está fuera de ``preflight.occupying``. La salida es
``report.html`` en la carpeta del trabajo, nunca en ``logs/``. De cada run se conserva el último que salió
bien: el anterior no se borra hasta que hay otro, y si el nuevo falla sigue sirviendo."""
from __future__ import annotations

import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from src.jobs import runner
from src.log_storage import content_size

FOLDER = "reports"          # inside the jobs folder
OUTPUT = "report.html"
_ERROR_CHARS = 500
_LOCK = threading.Lock()


class Busy(RuntimeError):
    """A report of another run is being built (its run id in ``run_id``)."""

    def __init__(self, run_id: str):
        super().__init__(run_id)
        self.run_id = run_id


@dataclass(frozen=True)
class Report:
    id: str
    run_id: str
    status: str             # running | ready | failed
    started: float
    finished: float | None
    size: int | None
    error: str
    events_size: int | None     # content of the events it was written from


def folder(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / FOLDER


def output(job_id: str, jobs_dir: Path | None = None) -> Path:
    return runner.job_dir(job_id, folder(jobs_dir)) / OUTPUT


def _error(job: dict, base: Path) -> str:
    """Why it failed: the exception of a traceback, else what the command said (rich wraps it)."""
    lines = [line.strip() for line in (runner.tail(job["id"], 0, base) or "").splitlines() if line.strip()]
    if not lines:
        return f"exit code {job['exit_code']}" if job["exit_code"] is not None else ""
    traceback = any("Traceback (most recent call last)" in line for line in lines)     # typer draws a box around it
    return (lines[-1] if traceback else " ".join(lines))[-_ERROR_CHARS:]


def _read(job: dict, jobs_dir: Path | None) -> Report:
    base = folder(jobs_dir)
    path = output(job["id"], jobs_dir)
    status = job["status"]
    if status != runner.RUNNING:
        status = "ready" if status == runner.FINISHED and path.is_file() else "failed"
    done = runner.exit_info(job["id"], base) or {}
    return Report(job["id"], job["spec"].get("run_id", ""), status, job["started"], done.get("ended"),
                  path.stat().st_size if status == "ready" else None,
                  _error(job, base) if status == "failed" else "", job["spec"].get("events_size"))


def latest(run_id: str, jobs_dir: Path | None = None) -> tuple[Report | None, Report | None]:
    """The last attempt and the last report that can be read, which is an earlier one while another
    is being written or after it failed."""
    found = [_read(j, jobs_dir) for j in runner.list_jobs(folder(jobs_dir)) if j["spec"].get("run_id") == run_id]
    return (found[0] if found else None), next((r for r in found if r.status == "ready"), None)


def start(run_id: str, events: Path, jobs_dir: Path | None = None) -> str:
    """Start the report of ``run_id`` (its events file chosen by the server) and return the job id;
    the one already being built for that run is returned as is. Raises ``Busy``."""
    base = folder(jobs_dir)
    with _LOCK:
        jobs = runner.list_jobs(base)
        running = next((j for j in jobs if j["status"] == runner.RUNNING), None)
        if running:
            if running["spec"].get("run_id") != run_id:
                raise Busy(running["spec"].get("run_id", ""))
            return running["id"]
        good = latest(run_id, jobs_dir)[1]
        for job in jobs:                            # of the earlier ones only the last good one stays
            if job["spec"].get("run_id") == run_id and (good is None or job["id"] != good.id):
                shutil.rmtree(runner.job_dir(job["id"], base), ignore_errors=True)
        command = lambda job: [sys.executable, "-u", str(runner.ROOT / "paravit.py"), "report",  # noqa: E731
                               str(Path(events).resolve()), "--output", str(job / OUTPUT)]
        return runner.start(command, {"run_id": run_id, "events_size": content_size(events)}, jobs_dir=base).id
