"""Lo que el usuario apunta de un run y en qué se distingue del anterior (docs/web_v2.md, "Notas")."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api import schemas
from src.api.compare import settings_diff
from src.api.launch_routes import get_store, write_guard
from src.api.service import RunStore
from src.i18n import tr
from src.run_notes import MAX_TAG, MAX_TAGS, MAX_TEXT, NotesUnreadable, make_note
from src.web.run_registry import RunInfo, timestamp_sort_key

router = APIRouter(prefix="/api", tags=["runs"])
# They change with nearly every run and say nothing of what was trained; Compare does list them.
_NOISE = ("git_commit", "git_dirty")


class NoteBody(BaseModel):
    text: str = Field(default="", max_length=MAX_TEXT)
    tags: list[str] = Field(default_factory=list, max_length=MAX_TAGS)


class RunNoteView(BaseModel):
    text: str
    tags: list[str]


class RunChanges(BaseModel):
    """What was set differently from the run before."""

    base_id: str | None = Field(description="The run it is compared with: the latest earlier one of the same dataset "
                                            "and model, else of the same dataset; null if this was the first.")
    base_title: str = ""
    same_model: bool = Field(default=False, description="``base_id`` trained the same model.")
    settings: list[schemas.CompareSetting] = Field(
        description="Settings that differ; ``values`` is [base run, this run].")
    environment: list[schemas.CompareSetting] = Field(description="The same of the machine and "
                                                                                       "its libraries (without the commit).")


def _run(run_id: str, store: RunStore) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


@router.post("/runs/{run_id}/note", response_model=RunNoteView, summary="Write the note and tags of a run",
             dependencies=[Depends(write_guard("note"))])
def write_note(body: NoteBody, run_id: str, store: RunStore = Depends(get_store)) -> RunNoteView:
    """Replaces the run's note; with no text and no tags it removes it. It goes to
    ``logs/run_notes.json``, never to the files of the run."""
    run = _run(run_id, store)
    try:
        note = make_note(body.text, body.tags)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=tr(
            "Up to {n} tags of {m} characters.", "Hasta {n} etiquetas de {m} caracteres.", n=MAX_TAGS, m=MAX_TAG)) from err
    try:
        store.notes.put(store.run_key(run), note)
    except NotesUnreadable as err:
        raise HTTPException(status_code=409, detail=tr(
            "logs/run_notes.json cannot be read, so it was not changed. The previous version is in run_notes.json.bak.",
            "logs/run_notes.json no se puede leer, así que no se ha cambiado. La versión anterior está en "
            "run_notes.json.bak.")) from err
    except OSError as err:
        raise HTTPException(status_code=507, detail=tr(
            "The note could not be written to disk.", "La nota no se pudo escribir en el disco.")) from err
    return RunNoteView(text=note.text, tags=list(note.tags))


def previous_run(run: RunInfo, runs: list[RunInfo]) -> RunInfo | None:
    """The latest run before this one with its dataset and model, else with its dataset."""
    when = timestamp_sort_key(run.timestamp)
    earlier = [r for r in runs if r.dataset == run.dataset and timestamp_sort_key(r.timestamp) < when]
    same = [r for r in earlier if r.model == run.model]
    return max(same or earlier, key=lambda r: timestamp_sort_key(r.timestamp), default=None)


@router.get("/runs/{run_id}/changes", response_model=RunChanges, summary="What changed since the previous run")
def changes(run_id: str, store: RunStore = Depends(get_store)) -> RunChanges:
    run = _run(run_id, store)
    base = previous_run(run, store.runs())
    if base is None:
        return RunChanges(base_id=None, settings=[], environment=[])
    diff = settings_diff([base, run])
    return RunChanges(base_id=base.run_id, base_title=store.row(base).title, same_model=base.model == run.model,
                      settings=diff.config, environment=[s for s in diff.environment if s.key not in _NOISE])
