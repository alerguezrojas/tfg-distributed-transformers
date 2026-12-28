"""Rutas de la página Launch y la guardia de todas las que escriben (docs/web_v2.md, "Rutas que escriben").

Todo lo que no es un GET pasa por ``write_guard``, la dependencia común de seguridad: modo solo
lectura, token (cookie), cabecera propia, ``Content-Type: application/json``, ``Origin`` y ``Sec-Fetch-Site``.
La API no habilita CORS, así que una web ajena no puede hacer la petición con cabecera propia (el
navegador exige un preflight que nadie contesta). Los procesos los lanza ``src/jobs/runner``
(argv, nunca shell); el servidor vuelve a validar todo y no se fía de ``/api/launch/check``.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, Query, Request

from src.api import launch, launch_schemas as ls, live_board, live_schemas, prefill, write_security
from src.api.predictor import Predictor
from src.api.service import RunStore
from src.i18n import tr
from src.jobs import job_queue, runner
from src.jobs.hardware import has_torch, no_torch

ACTION_HEADER = "X-Paravit-Action"
_REMEMBERED = 256                     # idempotency keys kept (the oldest are forgotten)

router = APIRouter(prefix="/api", tags=["launch"])


# ── State ───────────────────────────────────────────────────────────────────────────────────

@dataclass
class LaunchState:
    """What the write routes share: read-only flag, write token, where jobs live and the launches
    already made (idempotency key to body fingerprint and job id). One lock covers the whole
    validate-and-launch, so two clicks cannot both pass the preflight."""

    read_only: bool = False
    token: str | None = None         # None: no token required (--no-token, tests)
    jobs_dir: Path = runner.JOBS_DIR
    logs_dir: Path = runner.LOGS_DIR
    lock: threading.Lock = field(default_factory=threading.Lock)
    seen: OrderedDict[str, tuple[str, str]] = field(default_factory=OrderedDict)

    def remember(self, key: str, fingerprint: str, job_id: str) -> None:
        self.seen[key] = (fingerprint, job_id)
        while len(self.seen) > _REMEMBERED:
            self.seen.popitem(last=False)


def get_state(request: Request) -> LaunchState:
    return request.app.state.launch


def get_predictor(request: Request) -> Predictor:
    return request.app.state.predictor


def get_store(request: Request) -> RunStore:
    return request.app.state.store


# ── The guard ───────────────────────────────────────────────────────────────────────────────

def own_origin(request: Request) -> str:
    """The origin of the page that talks to this server: the scheme of this connection (``http``
    on 127.0.0.1) plus the ``Host`` header. ``TrustedHostMiddleware`` already limits its name to
    127.0.0.1 and localhost; the port is whatever the browser used (an SSH tunnel on another
    local port, the ``pnpm dev`` proxy)."""
    return f"{request.url.scheme}://{request.headers.get('host', '')}"


def write_locked(request: Request, state: LaunchState) -> bool:
    """The server asks for the write token and this browser has not presented it."""
    if state.token is None:
        return False
    return not write_security.token_matches(
        write_security.cookie_value(list(request.scope["headers"])), state.token)


def _forbidden(en: str, es: str, status: int = 403) -> HTTPException:
    return HTTPException(status_code=status, detail=tr(en, es))


#: Actions whose process imports PyTorch (the form of Launch says it among its checks).
_NEEDS_TORCH = frozenset({"launch", "benchmark", "inspect", "map", "classify"})


def write_guard(action: str, *, writes: bool = True,
                content_types: tuple[str, ...] = ("application/json",)) -> Callable[[Request], None]:
    """Dependency of every POST. ``action`` is the value the client must send in
    ``X-Paravit-Action``; ``writes`` is False for the checks with no effect (still guarded, they
    start processes of their own, but allowed in read-only mode). ``content_types`` is another one
    only for the upload of a file."""

    def guard(request: Request) -> None:
        state: LaunchState = request.app.state.launch
        if writes and state.read_only:
            raise _forbidden("The web is in read-only mode (paravit web --read-only): it does not change anything.",
                             "La web está en modo solo lectura (paravit web --read-only): no cambia nada.")
        if writes and write_locked(request, state):
            raise _forbidden("Writing needs the link that paravit web prints: open the web with it (it sets a cookie).",
                             "Para escribir hay que abrir la web con el enlace que imprime paravit web (pone una cookie).")
        if action in _NEEDS_TORCH and not has_torch():
            raise HTTPException(status_code=409, detail=no_torch())
        if request.headers.get(ACTION_HEADER) != action:
            raise HTTPException(status_code=403, detail=tr(
                "Missing or wrong {h} header.", "Falta la cabecera {h} o no es correcta.", h=ACTION_HEADER))
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type not in content_types:
            expected = ", ".join(content_types)
            raise HTTPException(status_code=415, detail=tr(
                "The content type must be {t}.", "El tipo de contenido debe ser {t}.", t=expected))
        origin = request.headers.get("origin")
        if origin is not None and origin != own_origin(request):
            raise _forbidden("Request from another origin.", "Petición desde otro origen.")
        site = request.headers.get("sec-fetch-site")
        if site is not None and site != "same-origin":
            raise _forbidden("Request from another site.", "Petición desde otro sitio.")

    return guard


# ── Reads ───────────────────────────────────────────────────────────────────────────────────

@router.get("/launch/options", response_model=ls.LaunchOptions, summary="What the Launch form offers")
def get_options(request: Request, state: LaunchState = Depends(get_state),
                predictor: Predictor = Depends(get_predictor)) -> ls.LaunchOptions:
    """Launchable configs with their defaults, strategies (and whether this machine can run
    them), GPUs from nvidia-smi, frequent models, logging presets and limits."""
    return launch.options(predictor, state.read_only, write_locked(request, state))


@router.get("/launch/prefill", response_model=ls.PrefillResult, summary="The form of an earlier run or job")
def get_prefill(run: str | None = Query(None, max_length=64, description="Run id."),
                job: str | None = Query(None, pattern=ls.JOB_ID_PATTERN, description="Job id."),
                state: LaunchState = Depends(get_state),
                store: RunStore = Depends(get_store)) -> ls.PrefillResult:
    """Rebuilds the Launch form to run something again with changes. Nothing is launched. Exactly
    one of ``run`` or ``job``. ``notes`` lists what the form could not carry over."""
    if (run is None) == (job is None):
        raise HTTPException(status_code=422, detail=tr("Give exactly one of run or job.",
                                                       "Indicar exactamente uno de run o job."))
    if job is not None:
        result = prefill.from_job(job, state.jobs_dir)
    else:
        found = store.get(run)
        result = prefill.from_run(found, state.jobs_dir) if found is not None else None
    if result is None:
        raise HTTPException(status_code=404, detail=tr("Run or job not found", "Run o job no encontrado"))
    return result


@router.get("/jobs", response_model=list[ls.JobRow], summary="Recent jobs")
def list_jobs(state: LaunchState = Depends(get_state),
              store: RunStore = Depends(get_store)) -> list[ls.JobRow]:
    """The jobs launched from this machine, newest first, with their state and (once it exists)
    the run they produce."""
    return [launch.job_row(j, store, state.jobs_dir, state.logs_dir)
            for j in runner.list_jobs(state.jobs_dir)[:launch.JOBS_SHOWN]]


@router.get("/live", response_model=live_schemas.LiveBoard, summary="What is running now")
def live(state: LaunchState = Depends(get_state),
         store: RunStore = Depends(get_store)) -> live_schemas.LiveBoard:
    """Runs training or gone silent, runs ended in the last hours and web jobs with no run yet,
    for the page Active (polled; see ``src/api/live_board.py``)."""
    return live_board.board(store, state.jobs_dir, state.logs_dir)


def _job_or_404(job_id: str, state: LaunchState, store: RunStore, lines: int) -> ls.JobDetail:
    detail = launch.job_detail(job_id, store, state.jobs_dir, state.logs_dir, lines)
    if detail is None:
        raise HTTPException(status_code=404, detail=tr("Job not found", "Job no encontrado"))
    return detail


JobId = PathParam(pattern=ls.JOB_ID_PATTERN, description="Job id (20260101_120000_ab12).")


@router.get("/jobs/{job_id}", response_model=ls.JobDetail, summary="One job with the tail of its output")
def get_job(job_id: str = JobId,
            lines: int = Query(launch.TAIL_LINES, ge=1, le=launch.MAX_TAIL_LINES),
            state: LaunchState = Depends(get_state),
            store: RunStore = Depends(get_store)) -> ls.JobDetail:
    return _job_or_404(job_id, state, store, lines)


# ── Writes (every one behind write_guard) ───────────────────────────────────────────────────

@router.post("/launch/check", response_model=ls.CheckResponse, summary="Check a form without launching",
             dependencies=[Depends(write_guard("check", writes=False))])
def check(form: ls.LaunchForm, state: LaunchState = Depends(get_state),
          predictor: Predictor = Depends(get_predictor),
          store: RunStore = Depends(get_store)) -> ls.CheckResponse:
    """Problems, preflight, the predictor's estimate, the measured cost of the recording options
    and the exact command. No effects (the estimate may profile a model in a child process the
    first time)."""
    a = launch.assess(form, state.jobs_dir)
    try:
        argv, env, text = launch.command_of(a.spec) if not a.problems else ([], {}, "")
    except ValueError:
        argv, env, text = [], {}, ""
    errors = bool(a.errors)
    return ls.CheckResponse(
        problems=a.problems, checks=a.checks, estimate=launch.estimate(a, predictor), command=argv,
        env=env, command_text=text, logging=launch._preset_view(a.logging),
        can_launch=not errors and bool(argv) and not state.read_only,
        needs_confirmation=bool(a.warnings), overhead=launch.overhead(a, store),
        can_queue=not a.queue_errors and bool(argv) and not state.read_only and job_queue.queue_available(),
        queue_needs_confirmation=bool(a.queue_warnings))


def _fingerprint(body: ls.LaunchRequest) -> str:
    """Hash of the form (without the key and the confirmation): same key, same form."""
    raw = body.model_dump_json(exclude={"idempotency_key", "confirm_warnings"})
    return hashlib.sha256(raw.encode()).hexdigest()


@router.post("/launch", response_model=ls.LaunchResult, summary="Launch a training",
             dependencies=[Depends(write_guard("launch"))])
def launch_job(body: ls.LaunchRequest, state: LaunchState = Depends(get_state),
               store: RunStore = Depends(get_store)) -> ls.LaunchResult:
    """Validates the form again, runs the preflight and starts the job as a detached process
    (``src/jobs/runner.launch``). Warnings need ``confirm_warnings``. A second request with the
    same ``idempotency_key`` returns the first job and launches nothing."""
    fingerprint = _fingerprint(body)
    with state.lock, job_queue.launching(state.jobs_dir):
        seen = state.seen.get(body.idempotency_key)
        if seen is not None:
            if seen[0] != fingerprint:
                raise HTTPException(status_code=409, detail=tr(
                    "That idempotency key was used for a different form.",
                    "Esa clave de idempotencia ya se usó con otro formulario."))
            return ls.LaunchResult(job=_job_or_404(seen[1], state, store, launch.TAIL_LINES),
                                   already_launched=True)
        a = launch.assess(body, state.jobs_dir)
        if a.errors:
            raise HTTPException(status_code=422, detail=" ".join(c.detail for c in a.errors))
        if a.warnings and not body.confirm_warnings:
            raise HTTPException(status_code=409, detail=tr(
                "There are warnings and the launch was not confirmed: {w}",
                "Hay avisos y el lanzamiento no se confirmó: {w}", w=" ".join(c.detail for c in a.warnings)))
        try:
            record = runner.launch(a.spec, state.jobs_dir)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        except OSError as err:
            raise HTTPException(status_code=500, detail=tr(
                "The process could not be started: {e}", "No se pudo arrancar el proceso: {e}", e=err)) from err
        state.remember(body.idempotency_key, fingerprint, record.id)
    return ls.LaunchResult(job=_job_or_404(record.id, state, store, launch.TAIL_LINES),
                           already_launched=False)


@router.post("/jobs/{job_id}/stop", response_model=ls.JobDetail, summary="Stop a running job",
             dependencies=[Depends(write_guard("stop"))])
def stop_job(_: ls.StopRequest, job_id: str = JobId, state: LaunchState = Depends(get_state),
             store: RunStore = Depends(get_store)) -> ls.JobDetail:
    """SIGTERM and then SIGKILL to the job's processes, only those ``runner`` verifies as its own
    (same boot, same start time). It can take up to 35 s for DDP jobs."""
    detail = _job_or_404(job_id, state, store, launch.TAIL_LINES)
    if detail.status != runner.RUNNING:
        raise HTTPException(status_code=409, detail=tr("The job is not running.", "El job no está en marcha."))
    runner.stop(job_id, jobs_dir=state.jobs_dir)
    return _job_or_404(job_id, state, store, launch.TAIL_LINES)

