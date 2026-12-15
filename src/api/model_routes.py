"""Rutas de la página Modelos (``/api/models``): solo GET, solo lectura.

El nombre se busca entre las fichas de ``src/models/cards.py``; nunca forma una ruta de fichero ni
construye una red.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api import model_catalog
from src.api import model_schemas as ms

router = APIRouter(prefix="/api", tags=["models"])


def get_catalog(request: Request) -> model_catalog.ModelCatalog:
    return request.app.state.models


@router.get("/models", response_model=ms.ModelCatalogView, summary="The networks with a sheet")
def list_models(catalog: model_catalog.ModelCatalog = Depends(get_catalog)) -> ms.ModelCatalogView:
    """Size, operations, stages and number of runs of every network, also those with no runs."""
    return catalog.index()


@router.get("/models/{name}", response_model=ms.ModelView, summary="One network")
def get_model(name: str, catalog: model_catalog.ModelCatalog = Depends(get_catalog)) -> ms.ModelView:
    """The sheet of a network: stages, what each block sees of the image, cost, weights and best
    runs. ``name`` may carry a weights tag, which is dropped."""
    try:
        return catalog.view(name)
    except model_catalog.UnknownModel as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
