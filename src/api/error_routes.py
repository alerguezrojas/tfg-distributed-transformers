"""Rutas de la pestaña Errors (``/api/runs/{id}/errors...``): dónde y cómo se equivoca un run."""
from __future__ import annotations

from typing import Any, Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from starlette.responses import Response

from src.api import cases
from src.api import error_schemas as S
from src.api.error_csv import CsvData, csv_confusion, csv_load, csv_only_epochs, csv_per_class
from src.api.error_data import (
    MAX_PAGE,
    THUMB_SIDE,
    VAL,
    BadRequest,
    Data,
    Loaded,
    Source,
    Unavailable,
    load,
    monitor_dir,
)
from src.api.error_samples import (
    Flip,
    Kind,
    Outcome,
    Sort,
    sample_detail,
    sample_image,
    samples_page,
)
from src.api.error_scores import (
    Criterion,
    calibration_view,
    curves_view,
    operating_view,
    subgroups_view,
)
from src.api.errors import confusion_view, overview, per_class_view
from src.api.service import RunStore
from src.i18n import tr
from src.runs.run_registry import RunInfo

router = APIRouter(prefix="/api", tags=["errors"])


def get_store(request: Request) -> RunStore:
    return request.app.state.store


def _run_or_404(store: RunStore, run_id: str) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _guard(store: RunStore, run_id: str, source: str, epoch: int | None,
           empty: Callable[[str], Any], build: Callable[[Loaded], Any],
           csv: Callable[[CsvData], Any] | None = None):
    """Load the data and build a view; ``empty(reason)`` answers when the run has none. ``csv``
    is the fallback of a validation view for a run with the CSVs of `--layers confusion` but
    without the prediction monitor, or for an epoch that only they tell."""
    run = _run_or_404(store, run_id)
    try:
        try:
            directory = monitor_dir(run, store.state(run), store.root) if csv and source == VAL else None
            if directory is not None and epoch in csv_only_epochs(run, directory):
                raise Unavailable
            return build(load(store, run, source, epoch))
        except Unavailable:
            if csv is None or source != VAL:
                raise
            return csv(csv_load(store, run, epoch))
    except Unavailable as exc:
        return empty(str(exc))
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _none(model):
    return lambda reason: model(available=False, reason=reason)


EPOCH = Query(default=None, ge=0, description="Inspected epoch (validation); default the best")
THRESHOLD = Query(default=None, gt=0.0, lt=1.0)


@router.get("/runs/{run_id}/errors", response_model=S.ErrorsOverview,
            summary="Errors tab: sources, epochs and the views with data")
def get_errors(run_id: str, source: Source | None = None, epoch: int | None = EPOCH,
               store: RunStore = Depends(get_store)) -> S.ErrorsOverview:
    """What the tab can show: the sources (validation monitor, test predictions), the inspected
    epochs (default: the best), the task and classes and which of the eight views have data."""
    run = _run_or_404(store, run_id)
    try:
        return overview(store, run, source, epoch)
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Unavailable as exc:
        return S.ErrorsOverview(available=False, reason=str(exc))


@router.get("/runs/{run_id}/errors/confusion", response_model=S.ConfusionResult,
            summary="Confusion matrix of a source and epoch")
def get_confusion(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  data: Data | None = None, threshold: float | None = THRESHOLD,
                  store: RunStore = Depends(get_store)) -> S.ConfusionResult:
    """Counts of true class (rows) against predicted class (columns). Multi-label tasks give the
    co-activation matrix (cell i, j: samples labelled i and predicted j) and the pairs ranked by
    lift. ``data=subset`` (default) is the monitored set whose samples a cell can list."""
    return _guard(store, run_id, source, epoch, _none(S.ConfusionResult),
                  lambda ld: confusion_view(ld, data, threshold), csv=csv_confusion)


@router.get("/runs/{run_id}/errors/samples", response_model=S.SamplePage,
            summary="Monitored samples with their prediction (filters, cells, worst errors)")
def get_samples(run_id: str, epoch: int | None = EPOCH, threshold: float | None = THRESHOLD,
                true: int | None = Query(default=None, ge=0), pred: int | None = Query(default=None, ge=0),
                cls: int | None = Query(default=None, ge=0), kind: Kind | None = None,
                outcome: Outcome = "all", flip: Flip = "all", sort: Sort = "position",
                offset: int = Query(default=0, ge=0), limit: int = Query(default=24, ge=1, le=MAX_PAGE),
                store: RunStore = Depends(get_store)) -> S.SamplePage:
    """A page of the validation samples the monitor follows, with filters: the confusion cell
    (``true`` and ``pred``), one class's TP, FP or FN (``cls`` and ``kind``), right or wrong, flips
    against the previous epoch, and a sort (highest loss first gives the worst errors)."""
    return _guard(store, run_id, VAL, epoch, _none(S.SamplePage),
                  lambda ld: samples_page(ld, threshold=threshold, true_class=true, pred_class=pred,
                                          cls=cls, kind=kind, outcome=outcome, flip=flip, sort=sort,
                                          offset=offset, limit=limit))


@router.get("/runs/{run_id}/errors/samples/{pos}", response_model=S.SampleDetail,
            summary="One monitored sample: its prediction and probability by epoch")
def get_sample(run_id: str, pos: int, epoch: int | None = EPOCH, threshold: float | None = THRESHOLD,
               store: RunStore = Depends(get_store)) -> S.SampleDetail:
    return _guard(store, run_id, VAL, epoch, _none(S.SampleDetail),
                  lambda ld: sample_detail(ld, pos, threshold))


@router.get("/runs/{run_id}/errors/samples/{pos}/image", summary="Image of a monitored sample",
            response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_sample_image(run_id: str, pos: int, layer: Literal["tissue", "cam"] = "tissue",
                     epoch: int | None = EPOCH, size: int = Query(default=THUMB_SIDE, ge=32, le=512),
                     store: RunStore = Depends(get_store)) -> Response:
    """JPEG of the sample's monitor thumbnail enlarged to ``size`` px, or with its Grad-CAM map
    (only the samples of the Grad-CAM panel have one)."""
    run = _run_or_404(store, run_id)
    try:
        data = sample_image(load(store, run, VAL, epoch), pos, layer, size)
    except Unavailable as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except BadRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cases.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(content=data, media_type="image/jpeg")


@router.get("/runs/{run_id}/errors/per-class", response_model=S.PerClassResult,
            summary="Precision, recall and F1 of each class")
def get_per_class(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  data: Data | None = None, threshold: float | None = THRESHOLD,
                  store: RunStore = Depends(get_store)) -> S.PerClassResult:
    """Precision, recall and F1 of each class at ``threshold`` (default: the one the epoch
    recorded; the argmax in multiclass), with the samples of the class (support) and, for
    validation, the trend over the inspected epochs (each at its own recorded threshold unless
    ``threshold`` is given). A run completed from its weights has one: the trend is that of its CSV."""
    def build(ld: Loaded) -> S.PerClassResult:
        run = _run_or_404(store, run_id)
        only = csv_only_epochs(run, ld.directory) if ld.directory is not None else []
        return per_class_view(ld, data, threshold, csv_load(store, run, only[0]) if only else None)
    return _guard(store, run_id, source, epoch, _none(S.PerClassResult), build, csv=csv_per_class)


@router.get("/runs/{run_id}/errors/curves", response_model=S.CurvesResult,
            summary="ROC and precision-recall curves, threshold sweep and intervals")
def get_curves(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
               data: Data | None = None, threshold: float | None = THRESHOLD,
               n_boot: int = 0, per_class_ci: bool = False,
               store: RunStore = Depends(get_store)) -> S.CurvesResult:
    """ROC and PR per class and micro, macro AUC and AP, the metrics against the threshold, the
    per-class table at ``threshold`` and, with ``n_boot`` (200, 1000 or 2000), percentile
    bootstrap intervals of the macro metrics (and of each class with ``per_class_ci``)."""
    return _guard(store, run_id, source, epoch, _none(S.CurvesResult),
                  lambda ld: curves_view(ld, data, threshold, n_boot, per_class_ci))


@router.get("/runs/{run_id}/errors/calibration", response_model=S.CalibrationResult,
            summary="Reliability diagram, ECE and calibration slope")
def get_calibration(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                    data: Data | None = None, bins: int = Query(default=15, ge=5, le=30),
                    store: RunStore = Depends(get_store)) -> S.CalibrationResult:
    return _guard(store, run_id, source, epoch, _none(S.CalibrationResult),
                  lambda ld: calibration_view(ld, data, bins))


@router.get("/runs/{run_id}/errors/operating-point", response_model=S.OperatingResult,
            summary="Sensitivity, specificity and predictive values at a chosen threshold")
def get_operating_point(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                        data: Data | None = None, cls: int = Query(default=0, ge=0),
                        criterion: Criterion = "fixed", threshold: float | None = THRESHOLD,
                        target: float = Query(default=0.90, gt=0.0, lt=1.0),
                        prevalence: float | None = Query(default=None, gt=0.0, lt=1.0),
                        n_boot: int = 200, store: RunStore = Depends(get_store)) -> S.OperatingResult:
    """One class against the rest (the probability of that class is thresholded, not the argmax in
    multiclass): a fixed or recorded threshold, the one that reaches a target sensitivity, or
    Youden's J, with bootstrap intervals, an optional prevalence for the predictive values and,
    for ordered classes, the cut-offs "grade >= k"."""
    return _guard(store, run_id, source, epoch, _none(S.OperatingResult),
                  lambda ld: operating_view(ld, data, cls, criterion, threshold, target, prevalence,
                                            n_boot))


@router.get("/runs/{run_id}/errors/subgroups", response_model=S.SubgroupResult,
            summary="Metrics by group (centre, sex, age band...)")
def get_subgroups(run_id: str, source: Source = VAL, epoch: int | None = EPOCH,
                  variable: str | None = None, bins: int = Query(default=4, ge=2, le=8),
                  threshold: float | None = THRESHOLD, min_size: int = Query(default=20, ge=1, le=1000),
                  n_boot: int = 200, store: RunStore = Depends(get_store)) -> S.SubgroupResult:
    return _guard(store, run_id, source, epoch, _none(S.SubgroupResult),
                  lambda ld: subgroups_view(ld, variable, bins, threshold, min_size, n_boot))
