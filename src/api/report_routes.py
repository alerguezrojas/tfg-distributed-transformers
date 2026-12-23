"""Informe HTML de un run (``paravit report``) pedido desde la web. Generarlo pasa por la guardia de
Launch (``write_guard``) y corre como proceso aparte (``src/jobs/reports.py``). El fichero se sirve
aislado: su JavaScript no comparte origen con la web (docs/web_v2.md, Informe)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from src.api import report_schemas as rs
from src.api.launch_routes import LaunchState, get_state, get_store, write_guard
from src.api.service import RunStore
from src.i18n import tr
from src.jobs import reports
from src.log_storage import content_size, stored
from src.runs.inspector_data import resolve_inspect_dir
from src.runs.run_registry import RunInfo
from src.runs.size_limit import too_large_note

router = APIRouter(prefix="/api", tags=["reports"])

#: The report carries plotly inline. ``sandbox`` without ``allow-same-origin`` gives the page an
#: opaque origin (``allow-downloads`` is for the button that saves a figure) and ``default-src 'none'`` leaves it no way to ask anything: it cannot use the API.
REPORT_CSP = ("sandbox allow-scripts allow-downloads; default-src 'none'; script-src 'unsafe-inline'; "
              "style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; "
              "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def _run(store: RunStore, run_id: str) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _unavailable(run: RunInfo) -> str:
    """Why this run cannot have a report, or empty."""
    if run.events_path is None:
        return tr("This run has no events file (it was trained with --trace off, or before it existed).",
                  "Este run no tiene fichero de eventos (se entrenó con --trace off, o antes de que existiera).")
    return too_large_note(stored(run.events_path)) or ""


def _inspected(run: RunInfo, store: RunStore) -> Literal["yes", "pending", "no"]:
    if run.events_path is None:
        return "no"
    started = getattr(store.state(run), "monitor_start", None)
    folder = resolve_inspect_dir(run.events_path, started, store.root)
    if folder is None:                  # the same guess as the report's own loader
        folder = run.events_path.parent / f"inspect_{run.events_path.name.split('.')[0].removeprefix('events_')}"
    if folder.is_dir() and any(folder.glob("epoch_*.npz")):
        return "yes"
    return "pending" if started and store.summary(run).running else "no"


def _outdated(run: RunInfo, found: reports.Report) -> bool:
    try:
        return run.events_path is not None and found.events_size != content_size(run.events_path)
    except OSError:
        return False


def _view(run: RunInfo, store: RunStore, state: LaunchState) -> rs.RunReport:
    attempt, good = reports.latest(run.run_id, state.jobs_dir)
    failed = attempt is not None and attempt.status == "failed"
    return rs.RunReport(
        state=attempt.status if attempt else "none", reason=_unavailable(run), inspected=_inspected(run, store),
        file=rs.ReportFile(finished=good.finished or good.started, size=good.size, outdated=_outdated(run, good))
        if good else None,
        error=(attempt.error or tr("the process was cut short", "el proceso se cortó sin terminar")) if failed else "")


@router.get("/runs/{run_id}/report", response_model=rs.RunReport, summary="The report of a run")
def get_report(run_id: str, state: LaunchState = Depends(get_state),
               store: RunStore = Depends(get_store)) -> rs.RunReport:
    """Whether one can be written and how the last one asked from the web went."""
    return _view(_run(store, run_id), store, state)


@router.post("/runs/{run_id}/report", response_model=rs.RunReport, summary="Write the report of a run",
             dependencies=[Depends(write_guard("report"))])
def write_report(run_id: str, _: rs.ReportRequest, state: LaunchState = Depends(get_state),
                 store: RunStore = Depends(get_store)) -> rs.RunReport:
    """Starts ``paravit report`` as a detached process; one at a time."""
    run = _run(store, run_id)
    reason = _unavailable(run)
    if reason:
        raise HTTPException(status_code=409, detail=reason)
    try:
        reports.start(run.run_id, stored(run.events_path), state.jobs_dir)
    except reports.Busy as err:
        raise HTTPException(status_code=409, detail=tr(
            "The report of another run is being written ({r}): wait for it to end.",
            "Se está generando el informe de otro run ({r}): esperar a que termine.", r=err.run_id)) from err
    except OSError as err:
        raise HTTPException(status_code=500, detail=tr(
            "The process could not be started: {e}", "No se pudo arrancar el proceso: {e}", e=err)) from err
    return _view(run, store, state)


@router.get("/runs/{run_id}/report/html", summary="The report file", response_class=FileResponse,
            responses={200: {"content": {"text/html": {}}}})
def get_report_html(run_id: str, download: bool = False, state: LaunchState = Depends(get_state),
                    store: RunStore = Depends(get_store)) -> FileResponse:
    """The last report written for the run, to open (sandboxed) or, with ``download``, to save."""
    run = _run(store, run_id)
    found = reports.latest(run.run_id, state.jobs_dir)[1]
    if found is None:
        raise HTTPException(status_code=404, detail=tr("There is no report of this run.",
                                                       "No hay informe de este run."))
    stamp = run.events_path.name.split(".")[0].removeprefix("events_") if run.events_path else found.id
    return FileResponse(reports.output(found.id, state.jobs_dir), media_type="text/html",
                        filename=f"report_{stamp}.html",
                        content_disposition_type="attachment" if download else "inline",
                        headers={"Content-Security-Policy": REPORT_CSP})
