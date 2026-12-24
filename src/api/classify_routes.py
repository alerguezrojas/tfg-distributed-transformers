"""Probar una imagen con el checkpoint de un run (``src/api/classify.py``). La subida pasa por la
misma guardia que Launch (``write_guard``), con cuerpo binario en vez de JSON."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from src.api import classify, classify_schemas as cs
from src.api.launch_routes import get_store, write_guard
from src.api.service import RunStore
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


def _setup(request: Request, run: RunInfo, store: RunStore) -> classify.Setup:
    return classify.setup_of(run, store.root, request.app.state.predictor.profiles.catalog())


@router.get("/runs/{run_id}/classify", response_model=cs.ClassifyInfo,
            summary="Whether images can be classified with a run")
def get_classify(run_id: str, request: Request, store: RunStore = Depends(get_store)) -> cs.ClassifyInfo:
    try:
        setup = _setup(request, _run(store, run_id), store)
    except classify.Unavailable as err:
        return cs.ClassifyInfo(reason=str(err), max_bytes=classify.MAX_IMAGE_BYTES)
    return cs.ClassifyInfo(reason="", weights=setup.checkpoint.name, expects=setup.expects, medical=setup.dataset not in classify.NOT_MEDICAL,
                           max_bytes=classify.MAX_IMAGE_BYTES)


@router.post("/runs/{run_id}/classify", response_model=cs.Classification, summary="Classify one image",
             dependencies=[Depends(write_guard("classify", content_types=classify.CONTENT_TYPES))],
             openapi_extra={"requestBody": {"required": True, "content": {
                 kind: {"schema": {"type": "string", "format": "binary"}} for kind in classify.CONTENT_TYPES}}})
async def classify_image(run_id: str, request: Request, explain: bool = False,
                         store: RunStore = Depends(get_store)) -> cs.Classification:
    """The body is the image itself. It runs ``scripts/predict.py`` on the CPU, one at a time.
    With ``explain`` it also covers the image part by part to see what held up the answer."""
    run = _run(store, run_id)
    data = await request.body()
    try:
        setup = await run_in_threadpool(_setup, request, run, store)
        answer = await run_in_threadpool(classify.classify, setup, data, explain)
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
    return cs.Classification(**answer)
