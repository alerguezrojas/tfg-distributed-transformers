"""Completar la inspección de un run con los pesos que guardó (``paravit inspect``) desde la web. Pasa por
la guardia de Launch (``write_guard``) y corre como proceso aparte (``src/jobs/inspections.py``)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from src.analysis.io import START_FILE
from src.api import cases, classify, inspection_schemas as ins
from src.api.launch_routes import LaunchState, get_state, get_store, write_guard
from src.api.service import RunStore
from src.explore.dataset_view import inspect_dir_of
from src.explore.local import downloaded_models
from src.i18n import tr
from src.jobs import inspections
from src.run_manifest import read_manifest
from src.runs.run_registry import RunInfo
from src.runs.weights import from_pretrained

router = APIRouter(prefix="/api", tags=["inspection"])


def _run(store: RunStore, run_id: str) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _missing(run: RunInfo) -> str:
    directory = inspect_dir_of(run)
    if directory is None or not cases._epoch_files(directory):
        return "everything"
    if not cases.with_key(directory, "depth_plane"):
        return "blocks"
    return "nothing" if (directory / START_FILE).is_file() or not _start_here(run) else "start"


def _start_here(run: RunInfo) -> bool:
    """Whether the pretrained weights the run started from are on this machine. A name without its tag matches any: which
    one it was only timm knows, and the process says so if it is not here."""
    here = downloaded_models()
    known = run.model in here or run.model in {name.split(".")[0] for name in here}
    return known and from_pretrained(read_manifest(run.manifest_path) or {})


def _why_not(run: RunInfo, request: Request, store: RunStore) -> str:
    """Why its weights cannot be read here, or empty."""
    if store.summary(run).state == "running":
        return tr("The run has not ended.", "El run no ha terminado.")
    try:
        classify.setup_of(run, store.root, request.app.state.predictor.profiles.catalog(), loose=False)
    except classify.Unavailable as err:
        return str(err)
    return ""


def _view(run: RunInfo, request: Request, store: RunStore, state: LaunchState) -> ins.RunInspection:
    missing = _missing(run)
    possible = missing != "nothing" and not _why_not(run, request, store)
    if missing == "start" and not possible:         # what there is stands on its own: nothing to explain
        missing = "nothing"
    last = inspections.latest(run.run_id, state.jobs_dir)
    status = last.status if last else "none"
    after = cases.added_after(inspect_dir_of(run))
    error = (last.error or tr("the process was cut short.", "el proceso se cortó sin terminar.")) if status == "failed" else ""
    return ins.RunInspection(
        missing=missing, possible=possible,
        state=status if status in ("running", "failed") and missing != "nothing" else "none",
        share=last.share if last else None, error=error if missing != "nothing" else "",
        added=ins.Added(epoch=after[0], everything=after[1]) if after else None)


@router.get("/runs/{run_id}/inspection", summary="What the weights of a run can still tell")
def get_inspection(run_id: str, request: Request, state: LaunchState = Depends(get_state),
                   store: RunStore = Depends(get_store)) -> ins.RunInspection:
    return _view(_run(store, run_id), request, store, state)


@router.post("/runs/{run_id}/inspection", summary="Read what the run did not save from its weights",
             responses={404: {"description": "No such run"}, 409: {"description": "It cannot be done, or the GPU is busy"}},
             dependencies=[Depends(write_guard("inspect"))])
def start_inspection(run_id: str, _: ins.InspectionRequest, request: Request, state: LaunchState = Depends(get_state),
                     store: RunStore = Depends(get_store)) -> ins.RunInspection:
    """Starts ``scripts/inspect_run.py`` as a detached process; it only writes if the weights give
    again what the run saved."""
    run = _run(store, run_id)
    if _missing(run) == "nothing":
        raise HTTPException(status_code=409, detail=tr("This run already has it.", "Este run ya lo tiene."))
    if reason := _why_not(run, request, store):
        raise HTTPException(status_code=409, detail=reason)
    try:
        inspections.start(run.run_id, store.root, state.jobs_dir)
    except inspections.Busy as err:
        raise HTTPException(status_code=409, detail=tr(
            "The GPU is in use: wait for it to be free.", "La GPU está en uso: esperar a que quede libre.")) from err
    except OSError as err:
        raise HTTPException(status_code=500, detail=tr(
            "The process could not be started: {e}", "No se pudo arrancar el proceso: {e}", e=err)) from err
    return _view(run, request, store, state)
