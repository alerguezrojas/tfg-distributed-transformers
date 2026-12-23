"""Rutas de los barridos (``/api/sweeps``): el mismo entrenamiento varias veces cambiando un ajuste.

Un barrido son entradas normales de la cola más un fichero con lo que pasó con cada valor
(``src/jobs/sweeps.py``). Se escribe por la misma guardia que la cola, y cada valor se valida como si
se lanzara solo: el servidor no se fía de la comprobación previa.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam

from src.api import launch, launch_schemas as ls
from src.api.launch_routes import LaunchState, get_predictor, get_state, get_store, write_guard
from src.api.predictor import Predictor
from src.api.queue_routes import _reason
from src.api.service import RunStore
from src.i18n import tr
from src.jobs import hardware, job_queue, runner, sweeps

router = APIRouter(prefix="/api", tags=["sweeps"])
_GUARD = [Depends(write_guard("queue"))]
SweepId = PathParam(pattern=ls.SWEEP_ID_PATTERN, description="Sweep id (20260101_120000_ab12).")


def _with(form: ls.LaunchForm, key: str, value: str) -> ls.LaunchForm:
    """The form with that setting changed (``value`` already read by ``sweeps.parse_values``)."""
    if key in ("seed", "batch_size", "epochs"):
        return form.model_copy(update={key: int(value)})
    if key in ("model", "precision"):
        return form.model_copy(update={key: value})
    return form.model_copy(update={"overrides": {**form.overrides, key: value}})


def _bad(err: sweeps.BadSweep) -> str:
    fields = {"k": err.key, "v": err.value}
    return {
        "key": lambda: tr("'{k}' cannot be varied.", "'{k}' no se puede variar.", **fields),
        "one": lambda: tr("{k}: '{v}' must be 1 or more.", "{k}: '{v}' tiene que ser 1 o más.", **fields),
        "decay": lambda: tr("{k}: '{v}' is not between 0 and 1.", "{k}: '{v}' no está entre 0 y 1.", **fields),
        "whole": lambda: tr("{k}: '{v}' is not a whole number.", "{k}: '{v}' no es un número entero.", **fields),
        "switch": lambda: tr("{k}: '{v}' is not true or false.", "{k}: '{v}' no es true ni false.", **fields),
        "number": lambda: tr("{k}: '{v}' is not a positive number.", "{k}: '{v}' no es un número positivo.", **fields),
        "precision": lambda: tr("'{v}' is not a precision.", "'{v}' no es una precisión.", **fields),
        "repeated": lambda: tr("Repeated values: {v}.", "Valores repetidos: {v}.", **fields),
        "count": lambda: tr("A sweep takes between {a} and {b} values, and there are {v}.",
                            "Un barrido lleva entre {a} y {b} valores, y hay {v}.", a=sweeps.MIN_VALUES, b=sweeps.MAX_VALUES, **fields),
    }[err.code]()


def _read(body: ls.SweepForm, state: LaunchState) -> tuple[list[str], list[launch.Assessment], str]:
    """The values as they go in the command, each training assessed, and what is wrong with the sweep."""
    try:
        values = sweeps.parse_values(body.key, body.values)
    except sweeps.BadSweep as err:
        return [], [], _bad(err)
    gpus = hardware.gpus()
    read = [launch.assess(_with(body.form, body.key, v), state.jobs_dir, gpus) for v in values]
    if not any(a.problems for a in read) and sweeps.same_command([a.spec for a in read]):
        return values, read, tr("Changing {k} does not change this training: the strategy or the config ignores it.",
                                "Cambiar {k} no cambia este entrenamiento: la estrategia o la config lo ignoran.", k=body.key)
    return values, read, ""


def _warnings(read: list[launch.Assessment]) -> list[str]:
    return list(dict.fromkeys(c.detail for a in read for c in a.queue_warnings))


@router.post("/sweeps/check", response_model=ls.SweepCheck, summary="Check a sweep without queueing it",
             dependencies=[Depends(write_guard("check", writes=False))])
def check(body: ls.SweepForm, state: LaunchState = Depends(get_state),
          predictor: Predictor = Depends(get_predictor)) -> ls.SweepCheck:
    """What each value has wrong and what the predictor says of it, and the time of all of them."""
    values, read, problem = _read(body, state)
    items = [ls.SweepValueCheck(value=v, problems=[c.detail for c in a.queue_errors], estimate=launch.estimate(a, predictor))
             for v, a in zip(values, read)]
    timed = bool(items) and not any(i.estimate.skipped for i in items)
    return ls.SweepCheck(
        problem=problem, items=items, warnings=_warnings(read),
        total_s=sum(i.estimate.total_s for i in items) if timed else None,
        can_queue=bool(items) and not problem and not any(i.problems for i in items)
        and not state.read_only and job_queue.queue_available())


@router.post("/sweeps", response_model=ls.SweepAdded, summary="Queue a sweep", dependencies=_GUARD)
def add(body: ls.SweepRequest, state: LaunchState = Depends(get_state)) -> ls.SweepAdded:
    """All its trainings, together at the end of the queue, or none. The same ``idempotency_key``
    returns the first sweep and adds nothing."""
    key = "sweep:" + body.idempotency_key
    fingerprint = hashlib.sha256(body.model_dump_json(exclude={"idempotency_key", "confirm_warnings"}).encode()).hexdigest()
    with state.lock:
        seen = state.seen.get(key)
        if seen is not None:
            if seen[0] != fingerprint:
                raise HTTPException(status_code=409, detail=tr(
                    "That idempotency key was used for a different form.",
                    "Esa clave de idempotencia ya se usó con otro formulario."))
            return ls.SweepAdded(sweep_id=seen[1], already_queued=True, worker_started=False, first_position=0)
        values, read, problem = _read(body, state)
        problems = [problem] if problem else [
            f"{body.key}={v}: {c.detail}" for v, a in zip(values, read) for c in a.queue_errors]
        if problems:
            raise HTTPException(status_code=422, detail=" ".join(problems))
        warnings = _warnings(read)
        if warnings and not body.confirm_warnings:
            raise HTTPException(status_code=409, detail=tr(
                "There are warnings and the request was not confirmed: {w}",
                "Hay avisos y la petición no se confirmó: {w}", w=" ".join(warnings)))
        try:
            added = sweeps.add(body.key, values, [a.spec for a in read], state.jobs_dir, source="web")
        except job_queue.QueueUnavailable as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        except OSError as err:
            raise HTTPException(status_code=507, detail=tr(
                "Nothing was queued: the queue could not be written ({e}).",
                "No se encoló nada: no se pudo escribir la cola ({e}).", e=err.strerror or err)) from err
        state.remember(key, fingerprint, added["id"])
        waiting = [e["id"] for e in job_queue.pending(state.jobs_dir)]
    first = added["entries"][0]["id"]
    return ls.SweepAdded(sweep_id=added["id"], already_queued=False, worker_started=job_queue.ensure_worker(state.jobs_dir),
                         first_position=waiting.index(first) + 1 if first in waiting else 0)


def _item(item: sweeps.Item, store: RunStore, state: LaunchState) -> ls.SweepItem:
    record = runner.load(item.job_id, state.jobs_dir) if item.job_id else None
    run_id = launch._run_id_of(store, {**asdict(record), "status": item.state}, state.jobs_dir, state.logs_dir) if record else None
    run = store.get(run_id) if run_id else None
    row = store.row(run) if run else None
    return ls.SweepItem(
        value=item.value, entry_id=item.entry_id, state=item.state, job_id=item.job_id, run_id=run_id,
        reason=_reason(item.reason), metric_name=row.metric_name if row else None,
        best_val=row.best_val if row else None, epochs_done=row.epochs_done if row else None,
        duration_s=row.duration_s if row else None)


@router.get("/sweeps", response_model=list[ls.SweepView], summary="The latest sweeps")
def list_sweeps(state: LaunchState = Depends(get_state), store: RunStore = Depends(get_store)) -> list[ls.SweepView]:
    """Newest first, each value with its place (waiting, running, finished...) and the best validation
    value of its run."""
    return [ls.SweepView(id=s.id, key=s.key, created=s.created, user=s.user, strategy=str(s.spec.get("strategy") or ""),
                         config=str(s.spec.get("config") or ""), model=s.spec.get("model"),
                         items=[_item(i, store, state) for i in s.items])
            for s in sweeps.recent(state.jobs_dir)]


@router.delete("/sweeps/{sweep_id}", response_model=list[ls.SweepView], summary="Take the rest of a sweep out of the queue",
               dependencies=_GUARD)
def cancel(sweep_id: str = SweepId, state: LaunchState = Depends(get_state),
           store: RunStore = Depends(get_store)) -> list[ls.SweepView]:
    """Only what has not started: the one that trains and the finished ones stay."""
    with state.lock:
        try:
            gone = sweeps.cancel(sweep_id, state.jobs_dir)
        except job_queue.QueueUnavailable as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
    if gone is None:
        raise HTTPException(status_code=404, detail=tr("Sweep not found", "Barrido no encontrado"))
    return list_sweeps(state, store)
