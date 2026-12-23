"""Lo que se está ejecutando ahora: los datos de la página *Active* (``GET /api/live``).

Una sola respuesta resume todos los runs vivos, los que se quedaron en silencio y los que acaban de
terminar, más los trabajos lanzados desde la web que aún no tienen run. La página la pide cada pocos
segundos en lugar de abrir un flujo SSE por run (el navegador limita las conexiones por origen) y
avisa al usuario comparando una respuesta con la anterior.

Los estados salen de ``RunStore`` (con su caché por versión de fichero) y los trabajos, de
``src/api/launch`` (como en ``GET /api/jobs``, eso puede anotar en ``job.json`` el run de un trabajo
recién lanzado). Primero descarta por fecha de escritura, con un ``stat``, los runs que no se han
tocado en el último día; los que quedan se leen como en la página Runs: mientras un run escribe, cada
consulta vuelve a plegar su fichero de eventos entero (unos 0,1 s por cada 10 MB).

"Entrenando" pide aquí además un evento reciente: el estado de la web mira la fecha del fichero, y una
copia de logs sin conservarla (``cp``, ``scp`` sin ``-p``) haría pasar por vivo, unos minutos, a un run
muerto. Un run copiado de un clúster (``paravit sync``) trae la hora del reloj del clúster: se le
juzga con ese reloj (desfase medido al sincronizar, ``clock_offset_s``) y sus tiempos se devuelven en
el de este equipo. Los runs sin eventos (``--trace off``) salen mientras escriben su log, sin pasar por
"terminados" ni dar avisos: sin ``run_end`` no hay cómo saber cuándo acabaron.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.api import launch, launch_schemas as ls, live_schemas
from src.api.service import RunStore, _count, _num, live_progress, state_label
from src.jobs import runner
from src.log_storage import stored
from src.remote import state as remote_state
from src.runs.events_reader import (COMPLETED, DEFAULT_STALLED_AFTER_S, EARLY_STOPPED, FAILED,
                                   INTERRUPTED, RUNNING, STALLED, WAITING, RunState)
from src.runs.run_registry import RunInfo
from src.runs.run_status import run_state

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
                times.append(stored(path).stat().st_mtime)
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


def _gpus(state: RunState) -> tuple[list[live_schemas.LiveGpu], float | None]:
    if not state.systems:
        return [], None
    sample = state.systems[-1]
    gpus = sample.get("gpus")
    out = []
    for g in gpus if isinstance(gpus, list) else ():
        if isinstance(g, Mapping):
            out.append(live_schemas.LiveGpu(
                name=str(g.get("name") or "GPU"), util_pct=_num(g.get("util_pct")),
                mem_used_mb=_num(g.get("mem_used_mb")), mem_total_mb=_num(g.get("mem_total_mb")),
                power_w=_num(g.get("power_w")), temp_c=_num(g.get("temp_c"))))
    return out, _time_of(sample)


def _alert(event: Mapping[str, Any] | None) -> live_schemas.LiveAlert | None:
    return None if event is None else live_schemas.LiveAlert(
        level=str(event.get("level") or "warning"), code=str(event.get("code") or ""),
        message=str(event.get("message") or ""), epoch=_count(event.get("epoch")))


def _alerts(state: RunState) -> dict[str, Any]:
    levels = [a.get("level") for a in state.alerts]
    critical = [a for a in state.alerts if a.get("level") == "critical"]
    return {"warnings": levels.count("warning"), "criticals": len(critical),
            "last_alert": _alert(state.alerts[-1] if state.alerts else None),
            "last_critical": _alert(critical[-1] if critical else None)}


def _state_now(summary_state: str, run: RunInfo, state: RunState | None, now: float,
               remote: bool = False) -> str:
    """The run's state for this page. Training needs a recent event besides a recent file (a copy
    without its dates would look alive); a run too large to read is placed by its file alone.
    ``remote``: ``now`` is on the clock of the cluster that wrote the run (``RunStore`` judged it
    with this machine's clock, so its running/stalled is not to be trusted): the latest event
    decides, unless the run already ended."""
    if remote and state is not None and not state.too_large and state.run_end is None:
        seen = state.last_event_time
        if seen is not None and summary_state in (RUNNING, WAITING, STALLED):
            if now - seen <= DEFAULT_STALLED_AFTER_S:
                return RUNNING if state.n_events else WAITING
            return STALLED
    if summary_state == "unknown":
        return run_state(run, now)
    seen = state.last_event_time if state is not None else None
    if summary_state in (RUNNING, WAITING) and seen is not None and now - seen > DEFAULT_STALLED_AFTER_S:
        return STALLED
    return summary_state


def _remotes(jobs_dir: Path) -> list[live_schemas.RemoteSync]:
    """The remote clusters' state files (``paravit sync``); never touches the network."""
    out = []
    for raw in remote_state.read_states(jobs_dir):
        try:
            out.append(live_schemas.RemoteSync.model_validate(raw))
        except ValueError:
            continue
    return out


def live_run(store: RunStore, run: RunInfo, job_id: str | None = None,
             written_at: float | None = None, now: float | None = None,
             clock_offset: float | None = None) -> live_schemas.LiveRun:
    """One run as the page Active shows it. ``clock_offset``: the clock of the cluster that wrote it
    minus this one (None: a local run). A synced run stamps its events and files with the cluster's
    clock: its state is judged on that clock and its times are shown on this machine's."""
    now = time.time() if now is None else now
    remote = clock_offset is not None
    shift = clock_offset or 0.0
    now_there = now + shift
    if written_at is not None:
        written_at -= shift
    s = store.summary(run)
    state = store.latest(run)
    row = store.row(run, s)
    key = _state_now(s.state, run, state, now_there, remote)
    if key != row.state:
        row = row.model_copy(update={"state": key, "state_label": state_label(key)})
    training = key in (RUNNING, WAITING)
    out = live_schemas.LiveRun(run=row, best_epoch=s.best_epoch,
                          eta=s.eta.isoformat(timespec="seconds") if s.eta and training else None,
                          last_event_at=written_at, job_id=job_id)
    if state is None or state.too_large:
        return out

    def here(t: float | None) -> float | None:
        return None if t is None else t - shift

    gpus, gpus_at = _gpus(state)
    return out.model_copy(update={
        **_alerts(state),
        "progress": live_progress(state, training),
        "started_at": here(_time_of(state.run_start)),
        "last_event_at": here(state.last_event_time) or written_at,
        "ended_at": here(_time_of(state.run_end)),
        "samples_per_s": _samples_per_s(state),
        "gpus": gpus, "gpus_at": here(gpus_at)})


def _jobs(store: RunStore, jobs_dir: Path, logs_dir: Path, now: float) -> list[ls.JobRow]:
    """The recent web jobs: those still running, plus those launched in the last ``RECENT_HOURS``."""
    recent = now - RECENT_HOURS * 3600
    return [launch.job_row(j, store, jobs_dir, logs_dir)
            for j in runner.list_jobs(jobs_dir)[:launch.JOBS_SHOWN]
            if j["status"] == runner.RUNNING or j["started"] >= recent]


def _is_active(item: live_schemas.LiveRun, now: float) -> bool:
    if item.run.state in (RUNNING, WAITING):
        return True
    seen = item.last_event_at
    return item.run.state == STALLED and seen is not None and now - seen < ACTIVE_HOURS * 3600


def _ended_recently(item: live_schemas.LiveRun, now: float) -> bool:
    return (item.run.state in _ENDED_STATES and item.ended_at is not None
            and now - item.ended_at < RECENT_HOURS * 3600)


def board(store: RunStore, jobs_dir: Path, logs_dir: Path, now: float | None = None) -> live_schemas.LiveBoard:
    """What is running now, what went silent, what ended in the last hours and the jobs with no run."""
    now = time.time() if now is None else now
    remotes = _remotes(jobs_dir)
    offsets = {r.env: r.clock_offset_s or 0.0 for r in remotes}     # cluster clock minus ours
    jobs = _jobs(store, jobs_dir, logs_dir, now)
    job_of = {j.run_id: j.id for j in jobs if j.run_id}
    horizon = now - max(ACTIVE_HOURS, RECENT_HOURS) * 3600
    active, ended = [], []
    for run in store.runs():
        offset = offsets.get(run.env)
        written = _newest_write(run) - (offset or 0.0)
        if written < horizon:
            continue
        item = live_run(store, run, job_of.get(run.run_id), written + (offset or 0.0), now, offset)
        if _is_active(item, now):
            active.append(item)
        elif _ended_recently(item, now):
            ended.append(item)
    active.sort(key=lambda i: i.started_at or 0.0, reverse=True)
    ended.sort(key=lambda i: i.ended_at or 0.0, reverse=True)
    waiting = [j for j in jobs if j.run_id is None]
    return live_schemas.LiveBoard(now=now, active=active, ended=ended[:MAX_ENDED], jobs=waiting,
                             recent_hours=RECENT_HOURS, remotes=remotes)

