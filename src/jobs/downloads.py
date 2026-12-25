"""Descargas de Explorar como procesos aparte: la misma maquinaria que los entrenamientos
(``runner``), en su propia carpeta ``jobs/downloads/`` para que ni la cola ni las comprobaciones de GPU
las tomen por un entrenamiento. Siguen aunque se cierre la web."""
from __future__ import annotations

import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from src.explore import fetch
from src.i18n import get_lang
from src.jobs import runner

FOLDER = "downloads"
MAX_RUNNING = 3
SHOWN = 100                          # the newest downloads that are looked at
_PROGRESS = re.compile(rf"^{fetch.PROGRESS} (\d+) (\d+)$", re.MULTILINE)
_LOCK = threading.Lock()


class Busy(RuntimeError):
    """It is already being downloaded, or there are too many at once."""


@dataclass(frozen=True)
class Download:
    id: str
    kind: str
    name: str
    status: str                      # running | finished | failed | unknown
    done: int
    total: int
    started: float
    stopped: bool
    error: str


def folder(jobs_dir: Path | None = None) -> Path:
    return Path(jobs_dir or runner.JOBS_DIR) / FOLDER


def _read(job: dict, base: Path) -> Download:
    spec = job["spec"]
    text = runner.tail(job["id"], 12, base) or ""
    seen = _PROGRESS.findall(text)
    done, total = (int(v) for v in seen[-1]) if seen else (0, int(spec.get("bytes", 0)))
    errors = [line.removeprefix("error: ") for line in text.splitlines() if line.startswith("error: ")]
    return Download(job["id"], spec.get("kind", ""), spec.get("name", ""), job["status"], done, total, job["started"],
                    bool((runner.exit_info(job["id"], base) or {}).get("stopped")), errors[-1] if errors else "")


def all_downloads(jobs_dir: Path | None = None) -> list[Download]:
    """Newest first."""
    base = folder(jobs_dir)
    return [_read(j, base) for j in runner.list_jobs(base)[:SHOWN]]


def latest(jobs_dir: Path | None = None) -> dict[tuple[str, str], Download]:
    """The last download of each thing."""
    out: dict[tuple[str, str], Download] = {}
    for d in all_downloads(jobs_dir):
        out.setdefault((d.kind, d.name), d)
    return out


def start(kind: str, name: str, jobs_dir: Path | None = None) -> str:
    """Start the download of a catalogued name and return its id. Raises ``fetch.Refused`` or ``Busy``."""
    size, _ = fetch.check(kind, name)
    if kind == "hub":
        name = fetch.hub_plan(name).target
    with _LOCK:
        running = [d for d in all_downloads(jobs_dir) if d.status == runner.RUNNING]
        if any((d.kind, d.name) == (kind, name) for d in running):
            raise Busy(f"{name} is already being downloaded")
        if len(running) >= MAX_RUNNING:
            raise Busy(f"there are already {MAX_RUNNING} downloads running")
        record = runner.start([sys.executable, "-m", "src.explore.fetch", kind, name, "--lang", get_lang()],
                              {"kind": kind, "name": name, "bytes": size}, jobs_dir=folder(jobs_dir))
    return record.id


def stop(job_id: str, jobs_dir: Path | None = None) -> str:
    return runner.stop(job_id, jobs_dir=folder(jobs_dir))
