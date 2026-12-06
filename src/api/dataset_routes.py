"""Rutas de la página Dataset (``/api/datasets``): solo GET, solo lectura.

El nombre del dataset se busca en el registro y el índice de clase se comprueba contra su número
de clases (``datasets.DatasetCatalog``); ninguno de los dos llega a formar una ruta de fichero.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.responses import Response

from src.api import dataset_schemas as ds
from src.api import datasets

router = APIRouter(prefix="/api", tags=["datasets"])

#: The pictures of a dataset only change when its files do: a browser may keep them a while.
IMAGE_CACHE = "private, max-age=300"


def get_catalog(request: Request) -> datasets.DatasetCatalog:
    return request.app.state.datasets


def _failure(exc: Exception) -> HTTPException:
    status = 503 if isinstance(exc, datasets.RegistryUnavailable) else 404
    return HTTPException(status_code=status, detail=str(exc))


@router.get("/datasets", response_model=list[ds.DatasetRow], summary="Every registered dataset")
def list_datasets(catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> list[ds.DatasetRow]:
    """One entry per dataset of the registry, also those with no runs or no data on this machine:
    task, classes, sizes, main metric, number of runs and the best result if there is one."""
    try:
        return catalog.index()
    except datasets.RegistryUnavailable as exc:
        raise _failure(exc) from exc


@router.get("/datasets/{name}", response_model=ds.DatasetView, summary="One dataset")
def get_dataset(name: str, catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> ds.DatasetView:
    """The fact sheet, the class distribution (with where it comes from), the examples on offer
    and the best runs of the dataset. ``name`` is looked up in the registry, never used as a path."""
    try:
        return catalog.view(name)
    except (datasets.UnknownDataset, datasets.RegistryUnavailable) as exc:
        raise _failure(exc) from exc


@router.get("/datasets/{name}/classes/{k}/image", summary="Example picture of one class",
            response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_example_image(name: str, k: int, catalog: datasets.DatasetCatalog = Depends(get_catalog)) -> Response:
    """A small JPEG of the example of class ``k`` (its position in ``distribution.classes``), when
    the dataset is on this machine."""
    try:
        data = catalog.image(name, k)
    except (datasets.UnknownDataset, datasets.UnknownClass, datasets.RegistryUnavailable) as exc:
        raise _failure(exc) from exc
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": IMAGE_CACHE})
