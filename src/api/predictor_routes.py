"""Rutas de la página Predictor (``/api/predictor/*`` y ``/api/runs/{id}/prediction``).

Viven aparte para que ``app.py`` solo las incluya; el estado (``Predictor``) cuelga de
``app.state.predictor``. Todo es de solo lectura: la API calcula con ``performance_model`` y lee
``logs/``; los parámetros fuera de su lista blanca o rango dan 422.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from src.i18n import tr
from src.api import predictor, predictor_schemas
from src.api.service import RunStore

router = APIRouter(prefix="/api", tags=["predictor"])
_D = predictor.DEFAULT
_L = predictor.LIMITS


def get_predictor(request: Request) -> predictor.Predictor:
    return request.app.state.predictor


def get_store(request: Request) -> RunStore:
    return request.app.state.store


def params_of(
    model: str = _D.model, gpu: str = _D.gpu, strategy: str = _D.strategy,
    n_gpus: int = Query(_D.n_gpus, ge=_L.n_gpus[0], le=_L.n_gpus[1]),
    micro_batches: int = Query(_D.micro_batches, ge=_L.micro_batches[0], le=_L.micro_batches[1]),
    precision: str = _D.precision, disk: str = _D.disk, dataset: str = _D.dataset,
    train: int = Query(_D.train, ge=_L.train[0], le=_L.train[1]),
    val: int | None = Query(None, ge=_L.train[0], le=_L.train[1]),
    batch: int = Query(_D.batch, ge=_L.batch[0], le=_L.batch[1]),
    epochs: int = Query(_D.epochs, ge=_L.epochs[0], le=_L.epochs[1]),
    img_size: int = _D.img_size,
    in_chans: int = Query(_D.in_chans, ge=1, le=64),
    num_classes: int = Query(_D.num_classes, ge=1, le=10000),
    rc: float | None = Query(None, ge=_L.rc[0], le=_L.rc[1]),
) -> predictor_schemas.PredictorParams:
    """The configuration of a request, with the numbers already inside their ranges."""
    return predictor_schemas.PredictorParams(
        model=model, gpu=gpu, strategy=strategy, n_gpus=n_gpus, micro_batches=micro_batches,
        precision=precision, disk=disk, dataset=dataset, train=train, val=val, batch=batch,
        epochs=epochs, img_size=img_size, in_chans=in_chans, num_classes=num_classes, rc=rc)


def _unprocessable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


@router.get("/predictor/options", response_model=predictor_schemas.PredictorOptions,
            summary="What the Predictor form offers")
def get_options(store: RunStore = Depends(get_store)) -> predictor_schemas.PredictorOptions:
    """Models, GPUs, strategies, precisions, image sizes, dataset presets, the defaults and the
    limits of every number."""
    return predictor.options(store)


@router.get("/predictor/estimate", response_model=predictor_schemas.PredictionView,
            summary="Prediction for one configuration")
def get_estimate(params: predictor_schemas.PredictorParams = Depends(params_of),
                 pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.PredictionView:
    """Time per epoch and in total, memory per GPU, energy, the formulas behind them and the
    predictor's record on that GPU. A model outside the curated table (or another resolution)
    is profiled the first time, in a child process: it can take a few seconds."""
    try:
        return predictor.estimate(pred, params)
    except (predictor.BadParams, predictor.CannotProfile) as exc:
        raise _unprocessable(exc) from exc


@router.get("/predictor/quality", response_model=predictor_schemas.QualityView,
            summary="Expected F1 and the predictor's error against measurements")
def get_quality(params: predictor_schemas.PredictorParams = Depends(params_of),
                pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.QualityView:
    try:
        return predictor.quality(pred, params)
    except (predictor.BadParams, predictor.CannotProfile) as exc:
        raise _unprocessable(exc) from exc


@router.get("/predictor/scaling", response_model=predictor_schemas.PredictorScalingView,
            summary="Scaling with the number of GPUs and cloud cost")
def get_scaling(params: predictor_schemas.PredictorParams = Depends(params_of),
                pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.PredictorScalingView:
    try:
        return predictor.scaling(pred, params)
    except (predictor.BadParams, predictor.CannotProfile) as exc:
        raise _unprocessable(exc) from exc


@router.get("/predictor/recommend", response_model=predictor_schemas.RecommendView,
            summary="Batch, strategy and precision for a network, some GPUs and a time")
def get_recommendation(params: predictor_schemas.PredictorParams = Depends(params_of),
                       hours: float | None = Query(None, ge=0.1, le=1000),
                       pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.RecommendView:
    """``strategy``, ``precision``, ``batch`` and ``epochs`` are what it answers, so the ones sent are
    ignored; ``n_gpus`` is how many GPUs there are."""
    try:
        return predictor.recommend_settings(pred, params, hours)
    except (predictor.BadParams, predictor.CannotProfile) as exc:
        raise _unprocessable(exc) from exc


@router.get("/predictor/benchmarks", response_model=list[predictor_schemas.BenchmarkItem],
            summary="Reports of `paravit benchmark`")
def get_benchmarks(store: RunStore = Depends(get_store)) -> list[predictor_schemas.BenchmarkItem]:
    return predictor.benchmarks(store)


@router.get("/predictor/benchmarks/{bench_id}", response_model=predictor_schemas.BenchmarkView,
            summary="One benchmark report")
def get_benchmark(bench_id: str, epochs: int = Query(30, ge=1, le=_L.epochs[1]),
                  store: RunStore = Depends(get_store)) -> predictor_schemas.BenchmarkView:
    """The summary, per-batch table, precision comparison, DDP scenarios and cloud cost of one
    report; ``epochs`` sets the length the cost is for."""
    view = predictor.benchmark(store, bench_id, epochs)
    if view is None:
        raise HTTPException(status_code=404, detail=tr("Benchmark report not found", "Informe de benchmark no encontrado"))
    return view


@router.get("/predictor/runs", response_model=predictor_schemas.RunPredictions,
            summary="The predictor against every real run")
def get_run_predictions(pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.RunPredictions:
    """What the predictor said for each run's own setup next to what it measured. The first call
    starts the pass over the logs in the background; ``running`` says whether it is still going."""
    return predictor.run_predictions(pred)


@router.get("/runs/{run_id}/prediction", response_model=predictor_schemas.PredictionSetup,
            summary="The Predictor form filled in from a run")
def get_run_setup(run_id: str, store: RunStore = Depends(get_store)) -> predictor_schemas.PredictionSetup:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return predictor.run_setup(store, run)


@router.get("/runs/{run_id}/estimate", response_model=predictor_schemas.RunLiveEstimate,
            summary="The predictor's answer for a run's own setup (live console)")
def get_run_estimate(run_id: str, store: RunStore = Depends(get_store),
                     pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.RunLiveEstimate:
    """Epoch time, images per second, peak memory and energy the predictor gives for the run's
    recorded setup, without its measurements. Read-only; it may profile the model the first time."""
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return predictor.run_live_estimate(pred, run)


@router.get("/runs/{run_id}/check", response_model=predictor_schemas.RunCheckView,
            summary="A run against its prediction and a benchmark of the same setup")
def get_run_check(run_id: str, store: RunStore = Depends(get_store),
                  pred: predictor.Predictor = Depends(get_predictor)) -> predictor_schemas.RunCheckView:
    """Epoch time, speed, memory and energy: predicted, by a benchmark of the same network, GPU,
    image size, batch and precision (if there is one) and as the run measured them."""
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return predictor.run_check(pred, run)
