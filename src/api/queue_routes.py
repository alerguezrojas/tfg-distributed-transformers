"""Rutas de la cola de trabajos (``/api/queue``): entradas pendientes y el estado de su trabajador.

Todas las escrituras pasan por ``write_guard`` (como Launch: solo lectura, token, cabecera propia,
Origin). Aquí solo se edita la cola; quien lanza es el trabajador (``src/jobs/queue_worker.py``),
un proceso aparte que arranca la primera vez que se encola algo y sale cuando la cola se vacía.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam

from src.api import launch, launch_schemas as ls
from src.api.launch_routes import LaunchState, _fingerprint, get_state, write_guard
from src.i18n import tr
from src.jobs import job_queue
from src.jobs.spec import JobSpec
from src.views import launch_form as lf

router = APIRouter(prefix="/api", tags=["queue"])
DONE_SHOWN = 10
_GUARD = [Depends(write_guard("queue"))]
EntryId = PathParam(pattern=ls.ENTRY_ID_PATTERN, description="Queue entry id (8 hex digits).")


def _reason(text: str | None) -> str | None:
    """Fixed reasons of the worker in the request's language; those that come from the validation
    or the preflight (``JobSpec.validate``) stay in English."""
    if text == job_queue.REASON_INTERRUPTED:
        return tr("The worker ended before it launched this entry.",
                  "El trabajador terminó antes de lanzar esta entrada.")
    return text


def _fields(entry: dict) -> dict:
    spec = entry.get("spec") or {}
    argv = _short(spec)
    return {"id": entry["id"], "strategy": str(spec.get("strategy") or ""),
            "config": str(spec.get("config") or ""), "model": spec.get("model"), "command_short": argv}


def _short(spec: dict) -> str:
    try:
        return lf.short_command(launch.command_of(JobSpec.from_dict(spec))[0])
    except (ValueError, TypeError):
        return ""


def _item(entry: dict, position: int) -> ls.QueueItem:
    return ls.QueueItem(position=position, queued=float(entry.get("queued", 0)),
                        user=str(entry.get("user", "")), gpus=list((entry.get("spec") or {}).get("gpus") or []),
                        **_fields(entry))


def view(state: LaunchState) -> ls.QueueView:
    done = job_queue.history(state.jobs_dir, DONE_SHOWN)
    return ls.QueueView(
        worker=job_queue.worker_state(state.jobs_dir),
        pending=[_item(e, i) for i, e in enumerate(job_queue.pending(state.jobs_dir), 1)],
        done=[ls.QueueDone(queued=float(e.get("queued", 0)), state=e.get("state", "launching"),
                           finished=e.get("finished"), job_id=e.get("job_id"), reason=_reason(e.get("reason")),
                           **_fields(e)) for e in done])


@router.get("/queue", response_model=ls.QueueView, summary="The queue of trainings")
def get_queue(state: LaunchState = Depends(get_state)) -> ls.QueueView:
    """Pending entries in launch order, the worker's state (running, paused or stopped) and the
    last ten entries already taken, each with its job or the reason it was not launched."""
    return view(state)


@router.post("/queue", response_model=ls.QueueAdded, summary="Add a training to the queue",
             dependencies=_GUARD)
def add(body: ls.LaunchRequest, state: LaunchState = Depends(get_state)) -> ls.QueueAdded:
    """Validates the form like ``/launch`` (a job running on the same GPUs is no obstacle: that is
    what the queue is for), stores the entry and starts the worker if none is alive. Warnings need
    ``confirm_warnings``. The same ``idempotency_key`` returns the first entry and adds nothing."""
    key, fingerprint = "queue:" + body.idempotency_key, _fingerprint(body)
    with state.lock:
        seen = state.seen.get(key)
        if seen is not None:
            if seen[0] != fingerprint:
                raise HTTPException(status_code=409, detail=tr(
                    "That idempotency key was used for a different form.",
                    "Esa clave de idempotencia ya se usó con otro formulario."))
            entry = next((e for e in job_queue.pending(state.jobs_dir) if e["id"] == seen[1]), None)
            if entry is not None:
                position = [e["id"] for e in job_queue.pending(state.jobs_dir)].index(entry["id"]) + 1
                return ls.QueueAdded(item=_item(entry, position), already_queued=True,
                                     worker_started=False, queue=view(state))
            # Already taken by the worker: the retry gets that entry back, nothing is queued again.
            gone = next((e for e in job_queue.history(state.jobs_dir, job_queue.HISTORY_KEPT) if e["id"] == seen[1]), None)
            if gone is None:
                raise HTTPException(status_code=409, detail=tr(
                    "That entry was removed from the queue.", "Esa entrada se quitó de la cola."))
            return ls.QueueAdded(item=_item(gone, 0), already_queued=True, worker_started=False, queue=view(state))
        a = launch.assess(body, state.jobs_dir)
        if a.queue_errors:
            raise HTTPException(status_code=422, detail=" ".join(c.detail for c in a.queue_errors))
        if a.queue_warnings and not body.confirm_warnings:
            raise HTTPException(status_code=409, detail=tr(
                "There are warnings and the request was not confirmed: {w}",
                "Hay avisos y la petición no se confirmó: {w}", w=" ".join(c.detail for c in a.queue_warnings)))
        try:
            entry = job_queue.enqueue(a.spec, state.jobs_dir, source="web")
        except job_queue.QueueUnavailable as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        state.remember(key, fingerprint, entry["id"])
    started = job_queue.ensure_worker(state.jobs_dir)
    position = len(job_queue.pending(state.jobs_dir))
    return ls.QueueAdded(item=_item(entry, position), already_queued=False, worker_started=started,
                         queue=view(state))


def _unavailable(call, *args):
    """``call(*args)``; a platform without ``fcntl`` is a 503 with the reason, not a crash."""
    try:
        return call(*args)
    except job_queue.QueueUnavailable as err:
        raise HTTPException(status_code=503, detail=str(err)) from err


def _missing() -> HTTPException:
    return HTTPException(status_code=404, detail=tr("Queue entry not found (it may have been launched).",
                                                     "Entrada de la cola no encontrada (puede que ya se lanzara)."))


@router.delete("/queue/{entry_id}", response_model=ls.QueueView, summary="Remove a pending entry",
               dependencies=_GUARD)
def remove(entry_id: str = EntryId, state: LaunchState = Depends(get_state)) -> ls.QueueView:
    with state.lock:
        if not _unavailable(job_queue.remove, entry_id, state.jobs_dir):
            raise _missing()
    return view(state)


@router.post("/queue/{entry_id}/move", response_model=ls.QueueView, summary="Move a pending entry",
             dependencies=_GUARD)
def move(body: ls.MoveRequest, entry_id: str = EntryId, state: LaunchState = Depends(get_state)) -> ls.QueueView:
    """One place ``up`` (earlier) or ``down``; 409 if it is already at that end."""
    with state.lock:
        ids = [e["id"] for e in job_queue.pending(state.jobs_dir)]
        if entry_id not in ids:
            raise _missing()
        if not _unavailable(job_queue.move, entry_id, body.direction, state.jobs_dir):
            raise HTTPException(status_code=409, detail=tr(
                "It is already at that end of the queue.", "Ya está en ese extremo de la cola."))
    return view(state)


@router.post("/queue/pause", response_model=ls.QueueView, summary="Pause the queue", dependencies=_GUARD)
def pause(_: ls.StopRequest, state: LaunchState = Depends(get_state)) -> ls.QueueView:
    """Nothing new is launched; the job that runs is not touched."""
    job_queue.pause(state.jobs_dir)
    return view(state)


@router.post("/queue/resume", response_model=ls.QueueView, summary="Resume the queue",
             dependencies=_GUARD)
def resume(_: ls.StopRequest, state: LaunchState = Depends(get_state)) -> ls.QueueView:
    job_queue.resume(state.jobs_dir)
    if job_queue.pending(state.jobs_dir):
        job_queue.ensure_worker(state.jobs_dir)
    return view(state)
