"""Probar una imagen con el checkpoint de un run y explicar una muestra de su monitor
(``src/api/classify.py``). Las dos pasan por la misma guardia que Launch (``write_guard``); la
subida, con cuerpo binario en vez de JSON."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path as FilePath

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from starlette.concurrency import run_in_threadpool

from src.api import cases, classify, classify_schemas as cs, cloud
from src.api.error_data import monitor_dir
from src.api.launch_routes import get_store, write_guard
from src.api.service import RunStore
from src.explore.data_paths import dataset_root
from src.i18n import tr
from src.runs.run_registry import RunInfo

router = APIRouter(prefix="/api", tags=["classify"])

#: The only route whose body is an image, and so the only one with a larger limit (app.py).
UPLOAD_PATH = r"/api/runs/[^/]+/classify"


def _run(store: RunStore, run_id: str) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _setup(request: Request, run: RunInfo, store: RunStore, loose: bool = True) -> classify.Setup:
    return classify.setup_of(run, store.root, request.app.state.predictor.profiles.catalog(), loose=loose)


def _sample_setup(request: Request, run: RunInfo, store: RunStore) -> tuple[classify.Setup, FilePath]:
    """What explaining a monitored sample needs. Raises ``classify.Unavailable``."""
    monitor = monitor_dir(run, store.state(run), store.root)
    if monitor is None:
        raise classify.Unavailable(tr("This run has no monitored samples.", "Este run no tiene muestras del monitor."))
    setup = _setup(request, run, store, loose=False)
    splits, root = setup.config["data"].get("splits"), dataset_root(setup.dataset)
    if splits and root and not (root / splits).is_file():
        raise classify.Unavailable(tr(
            "The split this run was trained with is not here: put {f} in the folder of the dataset ({d}).",
            "La partición con la que se entrenó este run no está aquí: hay que poner {f} en la carpeta del dataset ({d}).",
            f=FilePath(splits).name, d=root))
    return setup, monitor


@contextmanager
def _as_http() -> Iterator[None]:
    """The errors of ``classify`` as answers of the API."""
    try:
        yield
    except classify.Unavailable as err:
        raise HTTPException(status_code=409, detail=str(err)) from err
    except classify.BadImage as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except classify.Busy as err:
        raise HTTPException(status_code=409, detail=tr(
            "Another image is being classified or explained: wait for it to end (three minutes at most).",
            "Se está clasificando o explicando otra imagen: esperar a que termine (tres minutos como mucho).")) from err
    except classify.TimedOut as err:
        raise HTTPException(status_code=504, detail=tr(
            "The classification took over {s} s and was stopped.",
            "La clasificación pasó de {s} s y se detuvo.", s=classify.TIMEOUT_S)) from err
    except classify.Failed as err:
        raise HTTPException(status_code=500, detail=str(err)) from err


@router.get("/runs/{run_id}/classify", response_model=cs.ClassifyInfo,
            summary="Whether images can be classified with a run")
def get_classify(run_id: str, request: Request, store: RunStore = Depends(get_store)) -> cs.ClassifyInfo:
    run = _run(store, run_id)
    info = cs.ClassifyInfo(reason="", max_bytes=classify.MAX_IMAGE_BYTES)
    try:
        setup, _ = _sample_setup(request, run, store)
        info.weights, info.medical = setup.checkpoint.name, classify.medical(setup.dataset)
    except classify.Unavailable as err:
        info.samples = str(err)
    try:
        setup = _setup(request, run, store)
    except classify.Unavailable as err:
        info.reason = str(err)
        return info
    info.weights, info.medical = setup.checkpoint.name, classify.medical(setup.dataset)
    info.expects = setup.expects
    return info


@router.post("/runs/{run_id}/classify", response_model=cs.Classification, summary="Classify one image",
             dependencies=[Depends(write_guard("classify", content_types=classify.CONTENT_TYPES))],
             openapi_extra={"requestBody": {"required": True, "content": {
                 kind: {"schema": {"type": "string", "format": "binary"}} for kind in classify.CONTENT_TYPES}}})
async def classify_image(run_id: str, request: Request, explain: bool = False, place: bool = False,
                         store: RunStore = Depends(get_store)) -> cs.Classification:
    """The body is the image itself. It runs ``scripts/predict.py`` on the CPU, one at a time.
    With ``explain`` it also covers the image part by part to see what held up the answer; with ``place``
    it says where the image falls in the cloud of the run."""
    run = _run(store, run_id)
    data = await request.body()
    with _as_http():
        setup = await run_in_threadpool(_setup, request, run, store)
        answer = await run_in_threadpool(classify.classify, setup, data, explain, place)
    if place:
        answer["place"] = await run_in_threadpool(cloud.place_image, run, store.frame(run), answer.pop("vector"))
    return cs.Classification(**answer)


@router.post("/runs/{run_id}/errors/samples/{pos}/explain", summary="What the answer to a monitored sample rests on",
             responses={404: {"description": "No such run, or no such sample in its monitor set"}},
             dependencies=[Depends(write_guard("classify"))])
def explain_monitored(run_id: str, request: Request, pos: int = Path(ge=0),
                      store: RunStore = Depends(get_store)) -> cs.Classification:
    """The image is read again from the validation split and checked against the label and the
    thumbnail that the monitor stored. The answer is that of the checkpoint of the run, which may
    not be of the epoch on the page."""
    run = _run(store, run_id)
    with _as_http():
        setup, monitor = _sample_setup(request, run, store)
        stored = cases._monitor(monitor)
        if stored is None:
            raise classify.Unavailable(tr("The samples of the monitor cannot be read.",
                                          "No se pueden leer las muestras del monitor."))
        n = len(stored.indices)
        if pos >= n:
            raise HTTPException(status_code=404, detail=tr("Sample {p} is not in the monitor set (0-{n})",
                                                           "La muestra {p} no está en el conjunto del monitor (0-{n})",
                                                           p=pos, n=n - 1))
        return cs.Classification(**classify.explain_sample(setup, monitor, pos))
