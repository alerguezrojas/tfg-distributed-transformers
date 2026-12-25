"""Lo que un run terminado no guardó, sacado de sus pesos: ``scripts/inspect_run.py`` pedido desde la web,
como proceso aparte con la misma maquinaria que los entrenamientos (``runner``) y en su carpeta,
``jobs/inspections/<id>/``.

Usa la GPU unos segundos, así que cuenta como un trabajo que la ocupa (``preflight.occupying``) y no
arranca si hay otro o si la ocupa otro proceso. En una máquina sin GPU va por la CPU. De cada run
se conserva el último intento."""
from __future__ import annotations

import re
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from src.jobs import hardware, job_queue, preflight, runner

_ERROR_CHARS = 500
_STEP = re.compile(r"^Validación (\d+)/(\d+)$", re.MULTILINE)
_LOCK = threading.Lock()


class Busy(RuntimeError):
    """The GPU is not free: a job of ours (its id in ``job``) or another process (empty)."""

    def __init__(self, job: str = ""):
        super().__init__(job)
        self.job = job


@dataclass(frozen=True)
class Inspection:
    id: str
    status: str             # running | finished | failed
    share: float | None     # of the validation already read, while it runs
    error: str


def folder(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / preflight.INSPECTIONS


def _error(text: str) -> str:
    """The message the script leaves with, or the exception of a traceback. Empty if it was cut short: the last
    line is then how far it had got."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not (lines[-1].startswith("ERROR: ") or "Traceback (most recent call last)" in text):
        return ""
    return lines[-1].removeprefix("ERROR: ").removesuffix(" No se ha guardado nada.")[-_ERROR_CHARS:]


def _read(job: dict, base: Path) -> Inspection:
    text = runner.tail(job["id"], 0, base) or ""
    status = job["status"] if job["status"] in (runner.RUNNING, runner.FINISHED) else runner.FAILED
    if preflight.occupies(job):
        status = runner.RUNNING
    seen = _STEP.findall(text)
    share = int(seen[-1][0]) / max(1, int(seen[-1][1])) if seen and status == runner.RUNNING else None
    return Inspection(job["id"], status, share, _error(text) if status == runner.FAILED else "")


def _of(run_id: str, base: Path) -> list[dict]:
    return [j for j in runner.list_jobs(base) if j["spec"].get("run_id") == run_id]


def latest(run_id: str, jobs_dir: Path | None = None) -> Inspection | None:
    base = folder(jobs_dir)
    found = _of(run_id, base)
    return _read(found[0], base) if found else None


def command(run_id: str, root: Path, device: str) -> list[str]:
    return [sys.executable, "-u", str(runner.ROOT / "scripts" / "inspect_run.py"), run_id, "--root",
            str(Path(root).resolve()), "--device", device]


def _device(jobs_dir: Path | None) -> tuple[str, tuple[int, ...]]:
    """Where it runs: the first free GPU, or the CPU of a machine without any. Raises ``Busy``."""
    ours = preflight.occupying(jobs_dir)
    if ours:
        raise Busy(ours[0]["id"])
    gpus = hardware.gpus()
    if not gpus:
        return "cpu", ()
    free = next((g for g in gpus if not preflight.is_taken(g)), None)
    if free is None:
        raise Busy
    return "cuda", (free.index,)


def start(run_id: str, root: Path, jobs_dir: Path | None = None) -> str:
    """Start it detached and return the job id; the one already running for that run, as is. The
    caller has found ``run_id`` among the runs. Raises ``Busy``."""
    base = folder(jobs_dir)
    with _LOCK, job_queue.launching(jobs_dir):
        earlier = _of(run_id, base)
        running = next((j for j in earlier if preflight.occupies(j)), None)
        if running:
            return running["id"]
        device, gpus = _device(jobs_dir)
        for job in earlier:
            shutil.rmtree(runner.job_dir(job["id"], base), ignore_errors=True)
        return runner.start(command(run_id, root, device), {"run_id": run_id}, gpus, jobs_dir=base).id
