"""Rutas del mapa de un dataset antes de entrenar. La que lo pide pasa por la guardia de Launch (``write_guard``) y
corre como proceso aparte (``src/jobs/maps.py``); los nombres se buscan en el registro y entre las redes de la máquina."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from starlette.responses import Response

from src.api import dataset_map, datasets, map_schemas as ms
from src.api.dataset_routes import IMAGE_CACHE, _failure, get_catalog
from src.api.launch_routes import LaunchState, get_state, write_guard
from src.i18n import tr
from src.jobs import maps

router = APIRouter(prefix="/api/datasets/{name}/map", tags=["datasets"])
_NONE = {404: {"description": "No such dataset, or it has no map"}}
_ERRORS = (datasets.UnknownDataset, datasets.RegistryUnavailable)


def _none() -> HTTPException:
    return HTTPException(status_code=404, detail=tr("This dataset has no map yet.", "Este dataset no tiene mapa todavía."))


@router.get("", summary="Whether there is a map of the dataset, or one can be made", responses=_NONE)
def get_state_of(name: str, state: LaunchState = Depends(get_state),
                 catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> ms.MapState:
    try:
        return dataset_map.state(catalog, name, state.jobs_dir)
    except _ERRORS as err:
        raise _failure(err) from err


@router.get("/points", summary="The images of the dataset as a pretrained network sees them", responses=_NONE)
def get_points(name: str, state: LaunchState = Depends(get_state),
               catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> ms.DatasetMap:
    try:
        return dataset_map.view(catalog.info(name).name, state.jobs_dir)
    except _ERRORS as err:
        raise _failure(err) from err
    except dataset_map.NoMap as err:
        raise _none() from err


@router.get("/images/{i}", summary="One image of the map", response_class=Response,
            responses={200: {"content": {"image/jpeg": {}}}, **_NONE})
def get_image(name: str, i: int, state: LaunchState = Depends(get_state),
              catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> Response:
    try:
        data = dataset_map.thumbnail(catalog.info(name).name, i, state.jobs_dir)
    except _ERRORS as err:
        raise _failure(err) from err
    except dataset_map.NoMap as err:
        raise _none() from err
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": IMAGE_CACHE})


@router.post("", summary="Look at the dataset with a pretrained network", dependencies=[Depends(write_guard("map"))],
             responses={**_NONE, 409: {"description": "It cannot be done here, or the GPU is busy"},
                        500: {"description": "The process could not be started"}})
def make_map(name: str, body: ms.MapRequest, state: LaunchState = Depends(get_state),
             catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> ms.MapState:
    """Starts ``scripts/map_dataset.py`` as a detached process: it trains nothing and only reads the dataset."""
    now = get_state_of(name, state, catalog)
    if now.reason:
        raise HTTPException(status_code=409, detail=now.reason)
    network = body.network or now.network
    if network not in now.networks:
        raise HTTPException(status_code=409, detail=tr("That network is not on this machine.", "Esa red no está en esta máquina."))
    try:
        maps.start(catalog.info(name).name, network, state.jobs_dir)
    except maps.Busy as err:
        raise HTTPException(status_code=409, detail=tr(
            "The GPU is in use: wait for it to be free.", "La GPU está en uso: esperar a que quede libre.")) from err
    except OSError as err:
        raise HTTPException(status_code=500, detail=tr(
            "The process could not be started: {e}", "No se pudo arrancar el proceso: {e}", e=err)) from err
    return get_state_of(name, state, catalog)
