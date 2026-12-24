"""Las comparaciones guardadas de Comparar (docs/web_v2.md, "Comparaciones guardadas")."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from src.api.launch_routes import write_guard
from src.i18n import tr
from src.saved_comparisons import (
    MAX_ITEMS, MAX_NAME, MAX_SEARCH, ComparisonChanged, ComparisonsFile, ComparisonsUnreadable, SavedComparison,
    TooManyComparisons,
)

router = APIRouter(prefix="/api", tags=["comparisons"])
_GUARD = [Depends(write_guard("comparison"))]
_ID = Path(pattern=r"^[0-9a-f]{32}$")


def _file(request: Request) -> ComparisonsFile:
    return request.app.state.comparisons


class SavedComparisonView(BaseModel):
    id: str
    name: str
    search: str = Field(description="Query string of the Compare page, with its \"?\".")
    created: str


class SavedComparisons(BaseModel):
    items: list[SavedComparisonView] = Field(description="Newest first; empty if the file cannot be read.")
    problem: Literal["damaged", "missing"] | None
    detail: str


class ComparisonBody(BaseModel):
    name: str = Field(max_length=MAX_NAME)
    search: str = Field(max_length=MAX_SEARCH + 1)


class ComparisonRename(BaseModel):
    name: str = Field(max_length=MAX_NAME)
    seen: str | None = Field(default=None, description="The name the change was made on: if it is no longer that "
                                                       "one (another tab), nothing is written (412).")


def _view(saved: SavedComparison) -> SavedComparisonView:
    return SavedComparisonView(id=saved.id, name=saved.name, search=saved.search, created=saved.created)


def _unreadable(err: ComparisonsUnreadable) -> str:
    if err.missing:
        return tr("logs/comparisons.json is missing, but its copy comparisons.json.bak is there. To get the saved "
                  "comparisons back, rename the copy; to start again, delete it.",
                  "Falta logs/comparisons.json, pero está su copia, comparisons.json.bak. Para recuperar las "
                  "comparaciones guardadas, renombrar la copia; para empezar de cero, borrarla.")
    return tr("logs/comparisons.json cannot be read, so the saved comparisons are not shown and it will not be "
              "changed. The previous version is in comparisons.json.bak.",
              "logs/comparisons.json no se puede leer, así que las comparaciones guardadas no se muestran y no se "
              "cambiará. La versión anterior está en comparisons.json.bak.")


@contextmanager
def _writing() -> Iterator[None]:
    """The errors of a change, as the notes answer them."""
    try:
        yield
    except ComparisonsUnreadable as err:
        raise HTTPException(status_code=409, detail=_unreadable(err)) from err
    except KeyError as err:
        raise HTTPException(status_code=404, detail=tr("Saved comparison not found",
                                                       "Comparación guardada no encontrada")) from err
    except ComparisonChanged as err:
        raise HTTPException(status_code=412, detail=tr(
            "The name was changed somewhere else in the meantime, so nothing was changed.",
            "El nombre se cambió en otro sitio mientras tanto, así que no se ha cambiado nada.")) from err
    except TooManyComparisons as err:
        raise HTTPException(status_code=422, detail=tr(
            "There are already {n} saved comparisons: delete one first.",
            "Ya hay {n} comparaciones guardadas: hay que borrar alguna antes.", n=MAX_ITEMS)) from err
    except ValueError as err:
        raise HTTPException(status_code=422, detail=tr(
            "A name of 1 to {n} characters and a selection of Compare are needed.",
            "Hace falta un nombre de 1 a {n} caracteres y una selección de Comparar.", n=MAX_NAME)) from err
    except OSError as err:
        raise HTTPException(status_code=507, detail=tr(
            "The comparison could not be written to disk.",
            "La comparación no se pudo escribir en el disco.")) from err


@router.get("/comparisons", response_model=SavedComparisons, summary="The saved comparisons")
def list_comparisons(saved: ComparisonsFile = Depends(_file)) -> SavedComparisons:
    try:
        items = saved.all()
    except ComparisonsUnreadable as err:
        return SavedComparisons(items=[], problem="missing" if err.missing else "damaged", detail=_unreadable(err))
    return SavedComparisons(items=[_view(c) for c in reversed(items)], problem=None, detail="")


@router.post("/comparisons", response_model=SavedComparisonView, summary="Save a comparison", dependencies=_GUARD)
def create_comparison(body: ComparisonBody, saved: ComparisonsFile = Depends(_file)) -> SavedComparisonView:
    """Goes to ``logs/comparisons.json``. The runs are not checked: they may be gone later anyway."""
    with _writing():
        return _view(saved.add(body.name, body.search))


@router.post("/comparisons/{comparison_id}", response_model=SavedComparisonView, summary="Rename a saved comparison",
             dependencies=_GUARD)
def rename_comparison(body: ComparisonRename, comparison_id: str = _ID,
                      saved: ComparisonsFile = Depends(_file)) -> SavedComparisonView:
    with _writing():
        return _view(saved.rename(comparison_id, body.name, body.seen))


@router.delete("/comparisons/{comparison_id}", response_model=SavedComparisons, summary="Delete a saved comparison",
               dependencies=_GUARD)
def delete_comparison(comparison_id: str = _ID,
                      seen: str | None = Query(None, description="The name that was on screen: if it is no longer "
                                                                 "that one, nothing is deleted (412)."),
                      saved: ComparisonsFile = Depends(_file)) -> SavedComparisons:
    """Answers with the ones that are left."""
    with _writing():
        saved.remove(comparison_id, seen)
    return list_comparisons(saved)
