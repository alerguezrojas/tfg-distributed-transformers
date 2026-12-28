"""Rutas de Explorar. Las dos que escriben (descargar y parar) pasan por la misma guardia que Launch
(``write_guard``): solo aceptan nombres del catálogo o datasets de Hugging Face y lanzan ``src.explore.fetch`` como proceso aparte."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from src.api import datasets, explore, explore_schemas as es
from src.api.launch_routes import JobId, LaunchState, get_state, write_guard
from src.explore import fetch, hub
from src.i18n import tr
from src.jobs import downloads
from src.jobs.hardware import has_torch, no_torch

router = APIRouter(prefix="/api", tags=["explore"])


def get_explorer(request: Request) -> explore.Explorer:
    return request.app.state.explore


@router.get("/explore/models", response_model=es.ExploreModels, summary="Networks worth a try")
def explore_models(explorer: explore.Explorer = Depends(get_explorer)) -> es.ExploreModels:
    """Shelves of timm networks that no run has trained yet, each with the figures that put it there."""
    return explorer.models()


@router.get("/explore/models/families", response_model=es.ExploreFamilies, summary="Every family of timm")
def explore_families(explorer: explore.Explorer = Depends(get_explorer)) -> es.ExploreFamilies:
    """The whole catalogue by family, each with the outline of its most downloaded network."""
    return explorer.families()


@router.get("/explore/models/search", response_model=es.ModelSearch, summary="Search all of timm")
def search_models(q: str = Query("", max_length=80), limit: int = Query(24, ge=1, le=60),
                  offset: int = Query(0, ge=0, le=5000), family: str = Query("", max_length=60),
                  explorer: explore.Explorer = Depends(get_explorer)) -> es.ModelSearch:
    return explorer.search_models(q, limit, offset, family)


@router.get("/explore/datasets", response_model=es.ExploreDatasets, summary="Datasets worth a try")
def explore_datasets(explorer: explore.Explorer = Depends(get_explorer)) -> es.ExploreDatasets:
    """MedMNIST datasets the project can read and does not have yet, grouped by what they are good for."""
    try:
        return explorer.datasets()
    except datasets.RegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/explore/hub/training", response_model=es.HubTraining, summary="Train with a dataset of Hugging Face")
def hub_training(dataset: str = Query(max_length=200, description="``owner/name``"),
                 column: str = Query("", max_length=100, description="Column of the class; '' for its usual one."),
                 explorer: explore.Explorer = Depends(get_explorer)) -> es.HubTraining:
    """Whether it can be brought to this machine to train with it, what its splits will be and how the download goes."""
    try:
        return explorer.hub_training(f"{dataset}:{column}" if column else dataset)
    except hub.HubError as err:
        raise HTTPException(status_code=err.status, detail=str(err)) from err


def _refusal(err: fetch.Refused) -> HTTPException:
    return HTTPException(status_code=422, detail=tr("It cannot be downloaded: {e}", "No se puede descargar: {e}", e=err))


@router.post("/downloads", response_model=es.DownloadState, summary="Download a network or a dataset",
             responses={409: {"description": "It is on its way, or it needs PyTorch"}, 422: {"description": "It cannot be downloaded"}},
             dependencies=[Depends(write_guard("download"))])
def start_download(body: es.DownloadRequest, state: LaunchState = Depends(get_state),
                   explorer: explore.Explorer = Depends(get_explorer)) -> es.DownloadState:
    """Starts it as a detached process. Only names of the catalogue or datasets of Hugging Face; it checks the free space first."""
    if body.kind == "dataset" and not has_torch():        # MedMNIST: its reader is one of PyTorch
        raise HTTPException(status_code=409, detail=no_torch())
    try:
        downloads.start(body.kind, body.name, state.jobs_dir)
    except fetch.Refused as err:
        raise _refusal(err) from err
    except downloads.Busy as err:
        raise HTTPException(status_code=409, detail=tr(
            "It is already on its way, or there are three downloads running.",
            "Ya está en marcha, o hay tres descargas a la vez.")) from err
    return explorer.download_state(body.kind, body.name)


@router.post("/downloads/{job_id}/stop", response_model=es.DownloadState, summary="Stop a download",
             dependencies=[Depends(write_guard("stop"))])
def stop_download(_: es.DownloadStop, job_id: str = JobId, state: LaunchState = Depends(get_state),
                  explorer: explore.Explorer = Depends(get_explorer)) -> es.DownloadState:
    found = next((d for d in downloads.all_downloads(state.jobs_dir) if d.id == job_id), None)
    if found is None:
        raise HTTPException(status_code=404, detail=tr("Download not found", "Descarga no encontrada"))
    downloads.stop(job_id, state.jobs_dir)
    try:
        return explorer.download_state(found.kind, found.name)
    except hub.HubError:                     # stopped all the same: only its size is not known now
        return es.DownloadState(state="absent", total=found.total)
