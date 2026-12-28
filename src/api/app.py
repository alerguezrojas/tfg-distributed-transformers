"""Aplicación FastAPI de la web v2 (docs/web_v2.md).

Solo lectura de ``logs/`` salvo las rutas de Launch (``launch_routes.py``, con su guardia de
seguridad y el modo ``--read-only``; la misma guardia tiene el borrado de checkpoints de ``disk.py``). Nunca importa torch ni timm. Escucha solo en 127.0.0.1 y rechaza
cualquier otro ``Host`` (también frente a DNS rebinding). Sirve la API en ``/api`` y, si existe,
el frontend construido (``frontend/dist``) como SPA en ``/``.
"""
from __future__ import annotations

import base64
import hashlib
import platform
import socket
import subprocess
import threading
import time
import webbrowser
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Scope

from src.api import (
    benchmark_routes, case_schemas, cases, classify, classify_routes, cloud, cloud_schemas, compare, compare_schemas, comparison_routes, depth, depth_schemas, duel, duel_schemas,
    diagnosis, diagnosis_schemas,
    dataset_routes, datasets, disk, error_routes, explore, explore_hub, explore_routes, flow, import_routes, inside, inside_schemas, inspection_routes,
    launch_routes, map_routes, live_stream, model_catalog, model_routes, monitor_views, note_routes, predictor,
    predictor_routes, queue_routes, relief, relief_schemas, replay, report_routes, run_schemas, sheets, sheets_schemas, sweep_routes, training, training_schemas,
    xray, xray_schemas,
)
from src.api.best import best_by_dataset, standing
from src.api.index_store import IndexStore
from src.api import write_security
from src.api.service import RunStore
from src.saved_comparisons import ComparisonsFile
from src import i18n
from src.i18n import tr

HOST = "127.0.0.1"
DEFAULT_PORT = 8600
ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend" / "dist"
_ALLOWED_HOSTS = [HOST, "localhost"]
LANG_HEADER = "X-Paravit-Lang"


class _InlineScripts(HTMLParser):
    """Text of every ``<script>`` without ``src`` (the inline theme script of index.html): what
    the CSP hashes. An HTML parser, not a regex, so any valid end tag (``</script >``) counts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.scripts: list[str] = []
        self._current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script" and not any(name == "src" for name, _ in attrs):
            self._current = []

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self._current.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._current is not None:
            self.scripts.append("".join(self._current))
            self._current = None


router = APIRouter(prefix="/api", tags=["runs"])


def get_store(request: Request) -> RunStore:
    return request.app.state.store


def _run_or_404(store: RunStore, run_id: str):
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


@router.get("/runs", response_model=list[run_schemas.RunRow], summary="Runs table")
def list_runs(store: RunStore = Depends(get_store)) -> list[run_schemas.RunRow]:
    """Every run found under ``logs/``, newest first, with a one-sentence verdict."""
    return store.rows()


@router.get("/runs/best", response_model=list[run_schemas.BestRun], summary="Best run of each dataset")
def best_runs(store: RunStore = Depends(get_store)) -> list[run_schemas.BestRun]:
    """For each dataset, the finished run with the highest validation value of the dataset's main
    metric (fixed in its card: QWK, F1 or AUC), whichever metric the run chose its best epoch with;
    runs that did not record it are left out and counted. Declared before ``/runs/{run_id}``."""
    return best_by_dataset(store.ranking_rows())


@router.get("/runs/{run_id}/standing", response_model=run_schemas.RunStanding | None,
            summary="Place of a run among the ones of its dataset")
def get_standing(run_id: str, store: RunStore = Depends(get_store)) -> run_schemas.RunStanding | None:
    """With the metric, figures and runs of ``/runs/best``. Null while the run trains, if it did not
    record the metric or if there is no other to compare it with."""
    if store.get(run_id) is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return standing(store.ranking_rows(), run_id)


@router.get("/runs/{run_id}", response_model=run_schemas.RunDetail, summary="Run summary")
def get_run(run_id: str, store: RunStore = Depends(get_store)) -> run_schemas.RunDetail:
    """Configuration, final metrics, verdict and per-epoch curves of one run."""
    return store.detail(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/training", response_model=training_schemas.TrainingView,
            summary="Training tab: learning rate, pace and system load")
def get_training(run_id: str, store: RunStore = Depends(get_store)) -> training_schemas.TrainingView:
    """What the Training tab adds to ``/runs/{id}``: the learning rate per epoch (if the epoch
    table has it), seconds and samples per second per epoch and per batch, and the GPU and host
    samples of the ``system`` events. Each part says whether it is available and, if not, the
    option that produces it."""
    run = _run_or_404(store, run_id)
    live = store.summary(run).state == "running"
    return training.training_view(run, store.state(run), store.frame(run), store.epochs(run), live)


@router.get("/runs/{run_id}/replay", response_model=case_schemas.ReplayView,
            summary="Replay: every monitored sample's prediction at every epoch")
def get_replay(run_id: str, store: RunStore = Depends(get_store)) -> case_schemas.ReplayView:
    """What the replay of a training adds to the curves, the layer study and the cases: the
    predicted class of each monitored sample epoch by epoch and the training time so far."""
    run = _run_or_404(store, run_id)
    return replay.replay_view(run, store.state(run), store.frame(run), store.epochs(run))


@router.get("/runs/{run_id}/log", response_model=training_schemas.RunLog, summary="Training log (tail)")
def get_log(run_id: str, lines: int = Query(default=training.DEFAULT_LOG_LINES, ge=1,
                                            le=training.MAX_LOG_LINES),
            store: RunStore = Depends(get_store)) -> training_schemas.RunLog:
    """The last ``lines`` lines of the run's training log with the total line count (so the page
    can say it is showing the tail) and the lines that report an anomaly. A log over
    ``PARAVIT_WEB_MAX_BYTES`` is not read."""
    return training.log_view(_run_or_404(store, run_id), lines)


@router.get("/runs/{run_id}/stream", summary="Live stream of events and log (SSE)",
            response_class=StreamingResponse,
            responses={200: {"content": {"text/event-stream": {}},
                             "description": "Server-Sent Events: update, end"}})
async def get_stream(run_id: str, request: Request,
                     last_event_id: str | None = Header(default=None, max_length=64),
                     cursor: str | None = Query(default=None, max_length=64),
                     store: RunStore = Depends(get_store)) -> StreamingResponse:
    """What the run writes to its events and its log, as it writes it (``src/api/live_stream.py``).
    It resumes at ``Last-Event-ID`` (sent by the browser when it reconnects) or ``?cursor=``; without
    either, it starts with the whole events file and the tail of the log. It ends when the run does
    (a run without ``run_end``: with the state the Run page gives it)."""
    run = _run_or_404(store, run_id)
    start = live_stream.Cursor.parse(last_event_id) or live_stream.Cursor.parse(cursor)
    # The Run page's state: how a run without run_end (one that only has a log) ended.
    known = (await run_in_threadpool(store.summary, run)).state
    body = live_stream.stream(run.events_path, run.log_path, start, request.is_disconnected,
                              known_status=known, batch_csv=run.batch_csv_path)
    return StreamingResponse(body, media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/runs/{run_id}/layers", response_model=run_schemas.RunLayers, summary="Layer heatmaps")
def get_run_layers(run_id: str, store: RunStore = Depends(get_store)) -> run_schemas.RunLayers:
    """Layer x time matrices of the ``layers`` and ``activations`` events of the run."""
    return store.layers(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/layer-study", response_model=inside_schemas.LayerStudy,
            summary="Layer x epoch maps, LLRD check and readings")
def get_layer_study(run_id: str, store: RunStore = Depends(get_store)) -> inside_schemas.LayerStudy:
    """Every per-layer statistic as a layer x epoch matrix with its change against the first
    epoch, the layer-wise LR decay check (ViT only) and a few plain readings."""
    run = _run_or_404(store, run_id)
    return inside.layer_study(run.run_id, store.state(run))


def _unprocessable(exc: inside.BadParameter) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@router.get("/runs/{run_id}/architecture", response_model=inside_schemas.ArchitectureView,
            summary="Architecture figure coloured by a metric")
def get_architecture(run_id: str, metric: str | None = None,
                     sample: int | None = Query(default=None, ge=0),
                     block: int | None = Query(default=None, ge=0),
                     theme: Literal["light", "dark"] = "light",
                     store: RunStore = Depends(get_store)) -> inside_schemas.ArchitectureView:
    """The formal figure of the network (SVG, from the spec read off the real model), coloured by
    ``metric`` at capture ``sample`` (default: the latest); ``block`` picks the block of the detail.
    The scale is a single-hue blue; ``theme=dark`` inverts it so that "more" is the lighter end."""
    run = _run_or_404(store, run_id)
    try:
        return inside.architecture_view(store.state(run), metric, sample, block, theme == "dark")
    except inside.BadParameter as exc:
        raise _unprocessable(exc) from exc


@router.get("/runs/{run_id}/attention", response_model=inside_schemas.AttentionEntropy,
            summary="Attention entropy per block and head")
def get_attention(run_id: str, sample: int | None = Query(default=None, ge=0),
                  store: RunStore = Depends(get_store)) -> inside_schemas.AttentionEntropy:
    """Blocks x heads entropy at capture ``sample`` (default: the latest)."""
    run = _run_or_404(store, run_id)
    try:
        return inside.attention_view(store.state(run), sample)
    except inside.BadParameter as exc:
        raise _unprocessable(exc) from exc


@router.get("/runs/{run_id}/histograms", response_model=inside_schemas.RunHistograms,
            summary="Weight and gradient histograms by epoch")
def get_histograms(run_id: str, kind: str | None = None, group: str | None = None,
                   store: RunStore = Depends(get_store)) -> inside_schemas.RunHistograms:
    """The histograms of one layer ``group`` at every epoch, for ``kind`` weights or gradients."""
    run = _run_or_404(store, run_id)
    try:
        return inside.histograms_view(run.run_id, store.state(run), kind, group)
    except inside.BadParameter as exc:
        raise _unprocessable(exc) from exc


@router.get("/runs/{run_id}/alerts", response_model=inside_schemas.RunAlerts, summary="Health alerts")
def get_alerts(run_id: str, store: RunStore = Depends(get_store)) -> inside_schemas.RunAlerts:
    """Chronological alerts of the run and the verdict's grouped summary of them."""
    run = _run_or_404(store, run_id)
    summary = list(store.summary(run).verdict.problems)
    return inside.alerts_view(run.run_id, store.state(run), summary)


@router.get("/runs/{run_id}/classes", response_model=case_schemas.ClassReport,
            summary="Confusion matrix and per-class recall")
def get_classes(run_id: str, epoch: int | None = Query(default=None, ge=0),
                store: RunStore = Depends(get_store)) -> case_schemas.ClassReport:
    """Confusion matrix, recall per class and exact / within-one scores of the full validation
    set at ``epoch`` (default: the best epoch if it has data, else the last one)."""
    run = _run_or_404(store, run_id)
    try:
        return cases.class_report(run, store.summary(run).verdict.best_epoch, epoch)
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/runs/{run_id}/cases", response_model=case_schemas.CaseSet,
            summary="Samples of the Grad-CAM panel")
def get_cases(run_id: str, epoch: int | None = Query(default=None, ge=0),
              store: RunStore = Depends(get_store)) -> case_schemas.CaseSet:
    """The samples the monitor follows with Grad-CAM, with their prediction at ``epoch``
    (default: the best epoch if it has data, else the last one)."""
    run = _run_or_404(store, run_id)
    try:
        return cases.case_set(run, store.state(run), store.summary(run).verdict.best_epoch, epoch)
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/runs/{run_id}/cases/{k}/image", summary="Image of one case",
            response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_case_image(run_id: str, k: int, layer: str = "tissue",
                   epoch: int | None = Query(default=None, ge=0),
                   store: RunStore = Depends(get_store)) -> Response:
    """JPEG (512 px at most) of case ``k``: ``layer=tissue`` is the original image when the dataset
    is on this machine, else the monitor's thumbnail enlarged; ``layer=cam`` overlays the Grad-CAM
    map of ``epoch`` (default: the best one) on it."""
    run = _run_or_404(store, run_id)
    try:
        data = cases.case_image(run, store.state(run), store.summary(run).verdict.best_epoch,
                                k, layer, epoch)
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type="image/jpeg")


@router.get("/runs/{run_id}/cases/{k}/evolution", response_model=case_schemas.CamEvolution,
            summary="Grad-CAM maps of one case across epochs")
def get_cam_evolution(run_id: str, k: int,
                      max_epochs: int = Query(default=monitor_views.DEFAULT_STRIP, ge=2, le=64),
                      store: RunStore = Depends(get_store)) -> case_schemas.CamEvolution:
    """The epochs that stored a Grad-CAM map of panel case ``k`` (at most ``max_epochs``, evenly
    spaced, first and last included), with the class each map explains and the prediction. The
    images are ``/cases/{k}/image?layer=cam&epoch=``."""
    run = _run_or_404(store, run_id)
    try:
        return monitor_views.cam_evolution(run, k, max_epochs)
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/embeddings", response_model=case_schemas.EmbeddingView,
            summary="2-D projection of the embeddings")
def get_embeddings(run_id: str, epoch: int | None = Query(default=None, ge=0),
                   method: Literal["pca", "umap"] = "pca",
                   store: RunStore = Depends(get_store)) -> case_schemas.EmbeddingView:
    """The monitored samples projected to 2-D at ``epoch`` (default: the best epoch if it has
    embeddings, else the last one). ``umap`` falls back to ``pca`` (and says so in ``note``) when
    umap-learn is not installed. Each epoch is projected on its own axes."""
    run = _run_or_404(store, run_id)
    try:
        return monitor_views.embedding_view(run, store.summary(run).verdict.best_epoch, epoch, method)
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/runs/{run_id}/diagnosis", summary="What went well and wrong, question by question")
def get_diagnosis(run_id: str, store: RunStore = Depends(get_store)) -> diagnosis_schemas.Diagnosis:
    """Did it need more training, does it learn by heart, was it stable, which class fails... with what to do."""
    return diagnosis.view(store, _run_or_404(store, run_id))


@router.get("/runs/{run_id}/cloud", response_model=cloud_schemas.CloudView,
            summary="The monitored images as a cloud that moves during training")
def get_cloud(run_id: str, store: RunStore = Depends(get_store)) -> cloud_schemas.CloudView:
    """Every epoch with embeddings on the same three axes (the principal ones of the last), and how
    much each image has in common with its nearest ones. Without them: 200 with ``available: false``."""
    return cloud.view(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/depth",
            summary="In which block each answer is settled")
def get_depth(run_id: str, store: RunStore = Depends(get_store)) -> depth_schemas.DepthView:
    """What the network would already answer after each block and how ordered the images are there, for
    the epochs that keep it. Runs from before it was saved: 200 with ``available: false``."""
    return depth.view(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/sheets",
            summary="What each block makes of the followed images, epoch by epoch")
def get_sheets(run_id: str, store: RunStore = Depends(get_store)) -> sheets_schemas.SheetsView:
    """The images on the plane of each block, how ordered they are there and how much training changed it.
    Runs from before it was saved: 200 with ``available: false``."""
    return sheets.view(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/relief",
            summary="The error of the followed images as heights over a map")
def get_relief(run_id: str, store: RunStore = Depends(get_store)) -> relief_schemas.ReliefView:
    """How far each image is from its right answer at every inspected epoch, on the arrangement of the last
    one, and the failures that are alone or together. Without embeddings: 200 with ``available: false``."""
    return relief.view(_run_or_404(store, run_id))


@router.get("/runs/{run_id}/dynamics", response_model=case_schemas.DynamicsView,
            summary="Data cartography and flips between epochs")
def get_dynamics(run_id: str, store: RunStore = Depends(get_store)) -> case_schemas.DynamicsView:
    """Per monitored sample: mean confidence, variability, fraction of epochs right and region
    (easy / ambiguous / hard), plus the samples that flip between consecutive epochs. It needs two
    inspected epochs; without them the answer is 200 with ``available: false`` and the reason."""
    try:
        return monitor_views.dynamics_view(_run_or_404(store, run_id))
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _xray_call(fn, *args):
    """Run a radiograph reader and give its errors the HTTP status they deserve."""
    try:
        return fn(*args)
    except cases.BadEpoch as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/xray", response_model=xray_schemas.XrayIndex,
            summary="Radiograph of a run: what it holds")
def get_xray(run_id: str, store: RunStore = Depends(get_store)) -> xray_schemas.XrayIndex:
    """Epochs with a sample radiograph and with a step radiograph, the followed samples (thumbnail
    and true class), the blocks, the common grid, whether there is attention and how the time was
    measured. Without radiograph: 200 with ``available: false`` and the reason."""
    return _xray_call(xray.index, _run_or_404(store, run_id))


@router.get("/runs/{run_id}/xray/sample", response_model=xray_schemas.XraySample,
            summary="Maps of one sample, block by block")
def get_xray_sample(run_id: str, epoch: int = Query(ge=0), sample: int = Query(default=0, ge=0),
                    store: RunStore = Depends(get_store)) -> xray_schemas.XraySample:
    """Token energy, how much each block rewrites each token, attention per head and rollout of
    sample ``sample`` at ``epoch`` (404 if that epoch or sample has no radiograph)."""
    return _xray_call(xray.sample, _run_or_404(store, run_id), epoch, sample)


@router.get("/runs/{run_id}/xray/attention", response_model=xray_schemas.XrayAttention,
            summary="Where each stored query patch looks")
def get_xray_attention(run_id: str, epoch: int = Query(ge=0), sample: int = Query(default=0, ge=0),
                       block: int = Query(ge=0), head: int = Query(ge=0),
                       store: RunStore = Depends(get_store)) -> xray_schemas.XrayAttention:
    """The attention rows of one block and head (on demand: it is what weighs most); 404 when the
    sample, block or head is out of range or the radiograph has no rows."""
    return _xray_call(xray.attention, _run_or_404(store, run_id), epoch, sample, block, head)


@router.get("/runs/{run_id}/xray/step", response_model=xray_schemas.XrayStep,
            summary="Modules and times of one training step")
def get_xray_step(run_id: str, epoch: int = Query(ge=0),
                  store: RunStore = Depends(get_store)) -> xray_schemas.XrayStep:
    """Every leaf module with its activation statistics, histogram, gradient and forward time,
    plus the forward and backward time of each block and how the clock was read."""
    return _xray_call(xray.step, _run_or_404(store, run_id), epoch)


@router.get("/runs/{run_id}/flow", response_model=xray_schemas.FlowIndex,
            summary="The network in motion: what was recorded")
def get_flow(run_id: str, store: RunStore = Depends(get_store)) -> xray_schemas.FlowIndex:
    """Sizes of the network, followed images, and every snapshot of the training with the answer the
    network gave. Without recording: 200 with ``available: false`` and the reason."""
    return _xray_call(flow.index, _run_or_404(store, run_id))


@router.get("/runs/{run_id}/flow/frame", response_model=xray_schemas.FlowFrame,
            summary="Attention and neurons of one image at one step")
def get_flow_frame(run_id: str, step: int = Query(ge=0), sample: int = Query(default=0, ge=0),
                   store: RunStore = Depends(get_store)) -> xray_schemas.FlowFrame:
    """Attention of the class token per head and the activation of every MLP neuron (404 if that
    step or image was not recorded)."""
    return _xray_call(flow.frame, _run_or_404(store, run_id), step, sample)


@router.get("/runs/{run_id}/flow/neuron", response_model=xray_schemas.FlowNeuron,
            summary="One neuron through the training")
def get_flow_neuron(run_id: str, block: int = Query(ge=0), neuron: int = Query(ge=0),
                    sample: int = Query(default=0, ge=0),
                    store: RunStore = Depends(get_store)) -> xray_schemas.FlowNeuron:
    """Activation of one MLP neuron for one image at every recorded step."""
    return _xray_call(flow.neuron, _run_or_404(store, run_id), sample, block, neuron)


@router.get("/runs/{run_id}/flow/tensors", response_model=xray_schemas.FlowTensors,
            summary="Every matrix of one block")
def get_flow_tensors(run_id: str, step: int = Query(ge=0), block: int = Query(ge=0),
                     tokens: bool = Query(default=False, description="Only `x` and `out`: the tokens "
                                          "that come in and go out."),
                     store: RunStore = Depends(get_store)) -> xray_schemas.FlowTensors:
    """All the matrices the first image goes through in ``block`` and the weights that produce them
    (only at ``tensor_steps``)."""
    return _xray_call(flow.tensors, _run_or_404(store, run_id), step, block, tokens)


def _selection(store: RunStore, runs: str) -> list:
    """The runs of ``?runs=`` (see :func:`compare.resolve_runs`) or the HTTP error they deserve."""
    try:
        return compare.resolve_runs(store, runs)
    except compare.UnknownRun as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except compare.BadSelection as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/compare", response_model=compare_schemas.CompareView, summary="Compare runs of one dataset")
def get_compare(runs: str, aggregate: bool | None = None,
                store: RunStore = Depends(get_store)) -> compare_schemas.CompareView:
    """Headline, table of final values, metrics at the best epoch, overlaid curves, energy and F1
    per class of the runs ``runs`` (comma-separated ids, 1 to 12, one dataset). ``aggregate``
    averages the runs that differ only in the seed (default: when there are some)."""
    return compare.compare_view(store, _selection(store, runs), aggregate)


@router.get("/compare/speedup", response_model=compare_schemas.SpeedupView,
            summary="Speedup of the compared runs against a baseline")
def get_compare_speedup(runs: str, baseline: str | None = None,
                        store: RunStore = Depends(get_store)) -> compare_schemas.SpeedupView:
    """Epoch time of the baseline over each run's, with notes, the benchmark's prediction and the
    scaling against perfect data parallelism. ``baseline`` is a run id (default: a single-GPU
    fp32 run)."""
    selected = _selection(store, runs)
    try:
        return compare.speedup_view(store, selected, baseline)
    except compare.BadSelection as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/compare/duel", summary="Two of the compared runs, image by image")
def get_compare_duel(runs: str, first: str | None = None, second: str | None = None,
                     store: RunStore = Depends(get_store)) -> duel_schemas.DuelView:
    """Who answers each followed image well, whether the difference may be chance and whether the two together do
    better. ``first`` and ``second`` are ids of ``runs`` (default: the first two that follow the same images)."""
    try:
        return duel.view(store, _selection(store, runs), first, second)
    except duel.NotHere as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def inline_script_hashes(dist: Path) -> list[str]:
    """CSP sources (``'sha256-...'``) of the inline scripts of ``dist/index.html``. Computed from
    the built page when the app starts, so changing the theme script needs no edit here."""
    try:
        html = (dist / "index.html").read_text(encoding="utf-8")
    except OSError:
        return []
    parser = _InlineScripts()
    parser.feed(html)
    parser.close()
    return ["'sha256-" + base64.b64encode(hashlib.sha256(code.encode()).digest()).decode() + "'"
            for code in parser.scripts if code.strip()]


def content_security_policy(script_hashes: list[str]) -> str:
    """The CSP of every response: the page and the API are the same origin and nothing is loaded
    from elsewhere (fonts are self-hosted; ECharts and React set inline styles, hence
    ``style-src 'unsafe-inline'``). It is the safety net of the one ``dangerouslySetInnerHTML``
    (the architecture figure)."""
    return "; ".join([
        "default-src 'self'",
        " ".join(["script-src 'self'", *script_hashes]),
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "connect-src 'self'",
    ])


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds the security headers to every response (docs/web_v2.md, section Seguridad)."""

    def __init__(self, app, csp: str) -> None:
        super().__init__(app)
        self._headers = {
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "DENY",
        }

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        for name, value in self._headers.items():
            # A route that serves a page of its own says which policy it needs (the run report).
            if name != "Content-Security-Policy" or name.lower() not in response.headers:
                response.headers[name] = value
        # A run in progress changes under the page: never let a browser or proxy keep an answer
        # (a route whose answer changes rarely, like the example pictures of a dataset, says so itself).
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response


class LanguageMiddleware:
    """Pone el idioma de la cabecera ``X-Paravit-Lang`` (``en`` o ``es``; otro valor, inglés) en
    el ``ContextVar`` de ``src/i18n.py`` mientras dura la petición y lo restaura al acabar.
    ASGI puro, para que el valor llegue tal cual a los endpoints (síncronos, en un hilo)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw = dict(scope.get("headers") or []).get(LANG_HEADER.lower().encode(), b"")
        token = i18n.set_lang(raw.decode("latin-1"))
        try:
            await self.app(scope, receive, send)
        finally:
            i18n.reset_lang(token)


#: Vite names each built file after its content: a new build has other names, so they never go stale.
ASSET_CACHE = "public, max-age=31536000, immutable"


class SPAStaticFiles(StaticFiles):
    """Static files with the single-page-app fallback: an unknown path serves ``index.html``
    (the React router resolves it). The API keeps its own 404s."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        if path == "api" or path.startswith("api/"):
            raise StarletteHTTPException(status_code=404)
        try:
            response = await super().get_response(path, scope)
            # The page names the files of its build: it is asked for every time (a 304 if it is the same).
            known = path.startswith("assets/")
            response.headers["Cache-Control"] = ASSET_CACHE if known else "no-cache"
            return response
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            response = await super().get_response("index.html", scope)
            response.headers["Cache-Control"] = "no-cache"
            return response


async def _invalid_request(request: Request, exc: RequestValidationError) -> Response:
    """FastAPI's 422, which repeats what was sent: half a surrogate pair cannot be written back."""
    try:
        return await request_validation_exception_handler(request, exc)
    except UnicodeEncodeError:
        return JSONResponse(status_code=422, content={"detail": tr(
            "The text has a character that is not valid.", "El texto tiene un carácter que no es válido.")})


def create_app(root: Path | None = None, dist: Path | None = None, *, read_only: bool = False,
               token: str | None = None, index: IndexStore | None = None) -> FastAPI:
    """The app for the logs of ``root`` (default: this repository) and the frontend ``dist``.
    ``read_only`` turns off the routes that launch and stop jobs; ``token`` is the write token (None: not
    required): the routes that write need the cookie that ``?token=`` sets. ``index`` keeps what is read
    of the finished runs between starts (None: only in memory)."""
    # No /docs or /redoc: they load Swagger UI from a CDN without SRI, in the API's own origin.
    # /openapi.json stays (``pnpm gen:api`` reads it).
    app = FastAPI(title="ParaViT-Lab API", version="0.1.0", docs_url=None, redoc_url=None,
                  description="API over the logs/ of a ParaViT-Lab project. It mostly reads; "
                              "every route that writes goes through the same guard (docs/web_v2.md).")
    app.state.store = RunStore(root or ROOT, index=index)
    base = Path(root) if root else ROOT
    app.state.disk_lock = threading.Lock()
    app.state.launch = launch_routes.LaunchState(
        read_only=read_only, token=token, jobs_dir=base / "jobs", logs_dir=base / "logs")
    dist = DIST if dist is None else dist
    # Innermost first: the body limit and the token cookie sit inside the host check and headers.
    app.add_middleware(write_security.BodyLimitMiddleware,
                       larger={classify_routes.UPLOAD_PATH: classify.MAX_IMAGE_BYTES,
                               import_routes.UPLOAD_PATH: import_routes.MAX_ZIP_BYTES})
    app.add_middleware(write_security.TokenCookieMiddleware, token=token)
    app.add_middleware(SecurityHeadersMiddleware,
                       csp=content_security_policy(inline_script_hashes(dist)))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_ALLOWED_HOSTS)
    app.add_middleware(LanguageMiddleware)
    # Text only: it leaves out the pictures and the live stream (text/event-stream) by itself.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)
    app.state.comparisons = ComparisonsFile(app.state.store.root / "logs")
    app.state.predictor = predictor.Predictor.for_store(app.state.store)
    app.state.datasets = datasets.DatasetCatalog(app.state.store, app.state.predictor.profiles)
    app.state.models = model_catalog.ModelCatalog(app.state.store)
    app.state.explore = explore.Explorer(app.state.store, app.state.datasets, base / "jobs")
    app.add_exception_handler(RequestValidationError, _invalid_request)  # type: ignore[arg-type]
    app.include_router(router)
    app.include_router(error_routes.router)
    app.include_router(note_routes.router)
    app.include_router(disk.router)
    app.include_router(comparison_routes.router)
    app.include_router(import_routes.router)
    app.include_router(predictor_routes.router)
    app.include_router(launch_routes.router)
    app.include_router(queue_routes.router)
    app.include_router(sweep_routes.router)
    app.include_router(dataset_routes.router)
    app.include_router(model_routes.router)
    app.include_router(explore_routes.router)
    app.include_router(explore_hub.router)
    app.include_router(benchmark_routes.router)
    app.include_router(classify_routes.router)
    app.include_router(report_routes.router)
    app.include_router(inspection_routes.router)
    app.include_router(map_routes.router)

    if (dist / "index.html").is_file():
        app.mount("/", SPAStaticFiles(directory=dist, html=True), name="frontend")
    return app


def _open_when_ready(url: str, port: int, wait_s: float = 60) -> bool:
    """Open ``url`` in the browser once the port answers."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        if port_taken(port):
            return open_browser(url)
        time.sleep(0.2)
    return False


def port_taken(port: int) -> bool:
    """Does anything answer on ``port`` of this machine?"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((HOST, port)) == 0


def in_wsl(release: str | None = None) -> bool:
    return "microsoft" in (platform.release() if release is None else release).lower()


def url_of(port: int) -> str:
    """The address for the browser. From Windows, a program in WSL is at ``localhost``, not always at 127.0.0.1."""
    return ("http://localhost:" if in_wsl() else "http://127.0.0.1:") + str(port)


def open_browser(url: str) -> bool:
    """Open ``url`` in the browser of this machine; in WSL, in the one of Windows."""
    if not in_wsl():
        return webbrowser.open(url)
    for folder in ("", "/mnt/c/Windows/System32/"):       # the folders of Windows may not be in PATH
        try:
            subprocess.run([f"{folder}rundll32.exe", "url.dll,FileProtocolHandler", url], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=20)
            return True
        except (OSError, subprocess.SubprocessError):
            continue
    return False


def serve(port: int = DEFAULT_PORT, root: Path | None = None, read_only: bool = False,
          token: str | None = None, open_url: str | None = None, log_level: str = "info") -> None:
    """Run the app with uvicorn on 127.0.0.1 (the host is not configurable). ``open_url`` is opened in the
    browser as soon as it answers."""
    import uvicorn

    app = create_app(root, read_only=read_only, token=token, index=IndexStore(root or ROOT))
    app.state.store.warm()
    if open_url:
        threading.Thread(target=_open_when_ready, args=(open_url, port), daemon=True).start()
    uvicorn.run(app, host=HOST, port=port, log_level=log_level)


def dist_ready(dist: Path | None = None) -> bool:
    return ((DIST if dist is None else dist) / "index.html").is_file()
