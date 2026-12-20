"""Lo que se está ejecutando ahora: los datos de la página *Active* (``GET /api/live``).

Una sola respuesta resume todos los runs vivos, los que se quedaron en silencio y los que acaban de
terminar, más los trabajos lanzados desde la web que aún no tienen run. La página la pide cada pocos
segundos en lugar de abrir un flujo SSE por run (el navegador limita las conexiones por origen) y
avisa al usuario comparando una respuesta con la anterior.

Solo lee: el registro y los estados salen de ``RunStore`` (con su caché por versión de fichero) y los
trabajos, de ``src/api/launch``. Primero descarta por fecha de escritura, con un ``stat``, los runs
que no se han tocado en ``RECENT_HOURS``: con cientos de runs en ``logs/`` el coste es el de los vivos.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.api import launch, launch_schemas as ls, schemas
from src.api.service import RunStore, _count, _num, live_progress
from src.jobs import runner
from src.web.events_reader import (COMPLETED, EARLY_STOPPED, FAILED, INTERRUPTED, RUNNING, STALLED,
                                   WAITING, RunState)
from src.web.run_registry import RunInfo

RECENT_HOURS = 12.0          # how far back "ended" and the failed jobs look
ACTIVE_HOURS = 24.0          # a silent run (stalled) is listed while its latest event is this recent
MAX_ENDED = 10
_ENDED_STATES = (COMPLETED, EARLY_STOPPED, FAILED, INTERRUPTED)


def _newest_write(run: RunInfo) -> float:
    """Latest modification time of the run's events or log (0 if neither can be read)."""
    times = []
    for path in (run.events_path, run.log_path):
        try:
            if path is not None:
                times.append(path.stat().st_mtime)
        except OSError:
            pass
    return max(times, default=0.0)


def _time_of(event: Mapping[str, Any] | None) -> float | None:
    return _num(event.get("time")) if isinstance(event, Mapping) else None


def _samples_per_s(state: RunState) -> float | None:
    if state.batches:
        metrics = state.batches[-1].get("metrics")
        if isinstance(metrics, Mapping) and _num(metrics.get("samples_per_s")) is not None:
            return _num(metrics.get("samples_per_s"))
    if state.epoch_ends:
        train = state.epoch_ends[-1].get("train")
        if isinstance(train, Mapping):
            return _num(train.get("samples_per_s"))
    return None


def _gpus(state: RunState) -> tuple[list[schemas.LiveGpu], float | None]:
    if not state.systems:
        return [], None
    sample = state.systems[-1]
    gpus = sample.get("gpus")
    out = []
    for g in gpus if isinstance(gpus, list) else ():
        if isinstance(g, Mapping):
            out.append(schemas.LiveGpu(
                name=str(g.get("name") or "GPU"), util_pct=_num(g.get("util_pct")),
                mem_used_mb=_num(g.get("mem_used_mb")), mem_total_mb=_num(g.get("mem_total_mb")),
                power_w=_num(g.get("power_w")), temp_c=_num(g.get("temp_c"))))
    return out, _time_of(sample)


def _alerts(state: RunState) -> tuple[int, int, schemas.LiveAlert | None]:
    levels = [a.get("level") for a in state.alerts]
    last = state.alerts[-1] if state.alerts else None
    alert = None if last is None else schemas.LiveAlert(
        level=str(last.get("level") or "warning"), code=str(last.get("code") or ""),
        message=str(last.get("message") or ""), epoch=_count(last.get("epoch")))
    return levels.count("warning"), levels.count("critical"), alert


def live_run(store: RunStore, run: RunInfo, job_id: str | None = None,
             written_at: float | None = None) -> schemas.LiveRun:
    """One run as the page Active shows it."""
    s = store.summary(run)
    state = store.state(run)
    out = schemas.LiveRun(run=store.row(run, s), best_epoch=s.best_epoch,
                          eta=s.eta.isoformat(timespec="seconds") if s.eta else None,
                          last_event_at=written_at, job_id=job_id)
    if state is None or state.too_large:
        return out
    gpus, gpus_at = _gpus(state)
    warnings, criticals, last_alert = _alerts(state)
    return out.model_copy(update={
        "progress": live_progress(state, s.running),
        "started_at": _time_of(state.run_start),
        "last_event_at": state.last_event_time or written_at,
        "ended_at": _time_of(state.run_end),
        "samples_per_s": _samples_per_s(state),
        "gpus": gpus, "gpus_at": gpus_at,
        "warnings": warnings, "criticals": criticals, "last_alert": last_alert})


def _jobs(store: RunStore, jobs_dir: Path, logs_dir: Path, now: float) -> list[ls.JobRow]:
    """The recent web jobs: those still running, plus those launched in the last ``RECENT_HOURS``."""
    recent = now - RECENT_HOURS * 3600
    return [launch.job_row(j, store, jobs_dir, logs_dir)
            for j in runner.list_jobs(jobs_dir)[:launch.JOBS_SHOWN]
            if j["status"] == runner.RUNNING or j["started"] >= recent]


def _is_active(item: schemas.LiveRun, now: float) -> bool:
    if item.run.state in (RUNNING, WAITING):
        return True
    seen = item.last_event_at
    return item.run.state == STALLED and seen is not None and now - seen < ACTIVE_HOURS * 3600


def _ended_recently(item: schemas.LiveRun, now: float) -> bool:
    return (item.run.state in _ENDED_STATES and item.ended_at is not None
            and now - item.ended_at < RECENT_HOURS * 3600)


def board(store: RunStore, jobs_dir: Path, logs_dir: Path, now: float | None = None) -> schemas.LiveBoard:
    """What is running now, what went silent, what ended in the last hours and the jobs with no run."""
    now = time.time() if now is None else now
    jobs = _jobs(store, jobs_dir, logs_dir, now)
    job_of = {j.run_id: j.id for j in jobs if j.run_id}
    horizon = now - max(ACTIVE_HOURS, RECENT_HOURS) * 3600
    active, ended = [], []
    for run in store.runs():
        written = _newest_write(run)
        if written < horizon:
            continue
        item = live_run(store, run, job_of.get(run.run_id), written)
        if _is_active(item, now):
            active.append(item)
        elif _ended_recently(item, now):
            ended.append(item)
    active.sort(key=lambda i: i.started_at or 0.0, reverse=True)
    ended.sort(key=lambda i: i.ended_at or 0.0, reverse=True)
    waiting = [j for j in jobs if j.run_id is None]
    return schemas.LiveBoard(now=now, active=active, ended=ended[:MAX_ENDED], jobs=waiting,
                             recent_hours=RECENT_HOURS)

