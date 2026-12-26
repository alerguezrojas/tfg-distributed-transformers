"""Cálculos cortos que se piden desde la web y no son entrenamientos: procesos aparte con la misma maquinaria
(``runner``), cada clase en su carpeta de ``jobs/``. De cada cosa que se pide se conserva el último intento.

Usan la GPU unos segundos, así que cuentan como trabajos que la ocupan (``preflight.occupying``) y no
arrancan si hay otro o si la ocupa otro proceso. En una máquina sin GPU van por la CPU."""
from __future__ import annotations

import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.jobs import hardware, job_queue, preflight, runner

_ERROR_CHARS = 500
_LOCK = threading.Lock()


class Busy(RuntimeError):
    """The GPU is not free: a job of ours (its id in ``job``) or another process (empty)."""

    def __init__(self, job: str = ""):
        super().__init__(job)
        self.job = job


@dataclass(frozen=True)
class Attempt:
    id: str
    status: str             # running | finished | failed
    share: float | None     # of the images already read, while it runs
    error: str
    started: float          # time.time()


def _error(text: str) -> str:
    """The message the script leaves with, or the exception of a traceback. Empty if it was cut short: the last
    line is then how far it had got."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not (lines[-1].startswith("ERROR: ") or "Traceback (most recent call last)" in text):
        return ""
    return lines[-1].removeprefix("ERROR: ").removesuffix(" No se ha guardado nada.")[-_ERROR_CHARS:]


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


@dataclass(frozen=True)
class Kind:
    """A kind of these: its folder in ``jobs/``, what each one is asked for by (``key``, in its ``spec``) and the word
    that its script says before ``read/total``."""
    folder: str
    key: str
    word: str

    def base(self, jobs_dir: Path | None = None) -> Path:
        return Path(jobs_dir or runner.JOBS_DIR) / self.folder

    def _of(self, value: str, base: Path) -> list[dict]:
        return [j for j in runner.list_jobs(base) if j["spec"].get(self.key) == value]

    def latest(self, value: str, jobs_dir: Path | None = None) -> Attempt | None:
        base = self.base(jobs_dir)
        found = self._of(value, base)
        return self._read(found[0], base) if found else None

    def _read(self, job: dict, base: Path) -> Attempt:
        text = runner.tail(job["id"], 0, base) or ""
        status = job["status"] if job["status"] in (runner.RUNNING, runner.FINISHED) else runner.FAILED
        if preflight.occupies(job):
            status = runner.RUNNING
        seen = re.findall(rf"^{self.word} (\d+)/(\d+)$", text, re.MULTILINE)
        share = int(seen[-1][0]) / max(1, int(seen[-1][1])) if seen and status == runner.RUNNING else None
        return Attempt(job["id"], status, share, _error(text) if status == runner.FAILED else "", job["started"])

    def start(self, value: str, command: Callable[[str], list[str]], jobs_dir: Path | None = None) -> str:
        """Start ``command(device)`` detached and return the job id; the one already running for ``value``, as is.
        Raises ``Busy``."""
        base = self.base(jobs_dir)
        with _LOCK, job_queue.launching(jobs_dir):
            earlier = self._of(value, base)
            running = next((j for j in earlier if preflight.occupies(j)), None)
            if running:
                return running["id"]
            device, gpus = _device(jobs_dir)
            for job in earlier:
                shutil.rmtree(runner.job_dir(job["id"], base), ignore_errors=True)
            return runner.start(command(device), {self.key: value}, gpus, jobs_dir=base).id
