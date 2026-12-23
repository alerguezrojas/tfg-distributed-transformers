"""Lo que el usuario apunta de un run y en qué se distingue del anterior (docs/web_v2.md, "Notas")."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api import compare_schemas
from src.api.compare import TRACE, settings_diff
from src.api.launch_routes import get_store, write_guard
from src.api.service import RunStore
from src.i18n import tr
from src.run_notes import MAX_TAG, MAX_TAGS, MAX_TEXT, NoteChanged, NotesUnreadable, RunNote, make_note
from src.runs.run_registry import RunInfo, timestamp_sort_key

router = APIRouter(prefix="/api", tags=["runs"])
# They change with nearly every run and say nothing of what was trained; Compare does list them.
_NOISE = ("git_commit", "git_dirty")


class RunNoteView(BaseModel):
    text: str
    tags: list[str]


class NoteBody(BaseModel):
    text: str = Field(default="", max_length=MAX_TEXT)
    tags: list[str] = Field(default_factory=list, max_length=MAX_TAGS)
    seen: RunNoteView | None = Field(default=None, description="The note the change was made on: if it is no longer "
                                                               "that one (another tab), nothing is written (412).")


class NotesStatus(BaseModel):
    """Whether the notes can be read; if not, no run shows its own."""

    problem: Literal["damaged", "missing"] | None
    detail: str


class RunChanges(BaseModel):
    """What was set differently from the run before."""

    base_id: str | None = Field(description="The run it is compared with: the latest earlier one of the same dataset "
                                            "and model, else of the same dataset; null if this was the first.")
    base_title: str = ""
    same_model: bool | None = Field(default=None, description="``base_id`` trained the same model; null if one of the "
                                                              "two did not record which.")
    compared: int = Field(default=0, description="Configuration settings that could be compared; 0 is not \"nothing "
                                                 "changed\" but \"nothing recorded\".")
    settings: list[compare_schemas.CompareSetting] = Field(
        description="Settings that differ; ``values`` is [base run, this run].")
    environment: list[compare_schemas.CompareSetting] = Field(description="The same of the machine and "
                                                                                       "its libraries (without the commit).")


def _run(run_id: str, store: RunStore) -> RunInfo:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
    return run


def _unreadable(err: NotesUnreadable) -> str:
    if err.missing:
        return tr("logs/run_notes.json is missing, but its copy run_notes.json.bak is there. To get the notes back, "
                  "rename the copy; to start again, delete it.",
                  "Falta logs/run_notes.json, pero está su copia, run_notes.json.bak. Para recuperar las notas, "
                  "renombrar la copia; para empezar de cero, borrarla.")
    return tr("logs/run_notes.json cannot be read, so the notes are not shown and it will not be changed. The previous "
              "version is in run_notes.json.bak.",
              "logs/run_notes.json no se puede leer, así que las notas no se muestran y no se cambiará. La versión "
              "anterior está en run_notes.json.bak.")


@router.get("/notes", response_model=NotesStatus, summary="Whether the notes can be read")
def notes_status(store: RunStore = Depends(get_store)) -> NotesStatus:
    err = store.notes.problem()
    if err is None:
        return NotesStatus(problem=None, detail="")
    return NotesStatus(problem="missing" if err.missing else "damaged", detail=_unreadable(err))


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
        store.notes.put(store.run_key(run), note, RunNote(body.seen.text, tuple(body.seen.tags)) if body.seen else None)
    except NotesUnreadable as err:
        raise HTTPException(status_code=409, detail=_unreadable(err)) from err
    except NoteChanged as err:
        raise HTTPException(status_code=412, detail=tr(
            "The note was changed somewhere else in the meantime, so it was not saved.",
            "La nota se cambió en otro sitio mientras tanto, así que no se ha guardado.")) from err
    except OSError as err:
        raise HTTPException(status_code=507, detail=tr(
            "The note could not be written to disk.", "La nota no se pudo escribir en el disco.")) from err
    return RunNoteView(text=note.text, tags=list(note.tags))


def previous_run(run: RunInfo, runs: list[RunInfo]) -> RunInfo | None:
    """The latest run before this one with its dataset and model, else with its dataset."""
    when = timestamp_sort_key(run.timestamp)
    earlier = [r for r in runs if r.dataset == run.dataset and timestamp_sort_key(r.timestamp) < when]
    same = [r for r in earlier if run.model and r.model == run.model]
    # Two copies of one run share the date: the one of the same machine, and always the same one.
    return max(same or earlier, key=lambda r: (timestamp_sort_key(r.timestamp), r.env == run.env, r.run_id), default=None)


@router.get("/runs/{run_id}/changes", response_model=RunChanges, summary="What changed since the previous run")
def changes(run_id: str, store: RunStore = Depends(get_store)) -> RunChanges:
    run = _run(run_id, store)
    base = previous_run(run, store.runs())
    if base is None:
        return RunChanges(base_id=None, settings=[], environment=[])
    diff = settings_diff([base, run])
    return RunChanges(base_id=base.run_id, base_title=store.row(base).title,
                      same_model=base.model == run.model if base.model and run.model else None,
                      compared=sum(s.key != TRACE for s in [*diff.config, *diff.config_same]), settings=diff.config, environment=[s for s in diff.environment if s.key not in _NOISE])
