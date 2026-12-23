"""Traer a ``logs/`` los runs de un zip que sube el navegador (``src/run_import.py``). Pasa por la
misma guardia que Launch, con el zip como cuerpo en vez de JSON. Nada se sobrescribe."""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import IO

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.api.launch_routes import LaunchState, get_state, get_store, write_guard
from src.api.service import RunStore
from src.i18n import tr
from src.run_import import BadArchive, ImportReport, import_runs

router = APIRouter(prefix="/api", tags=["runs"])
UPLOAD_PATH = "/api/runs/import"
MAX_ZIP_BYTES = 2 << 30
CONTENT_TYPE = "application/zip"
_SHOWN = 20
_LOCK = threading.Lock()


class ImportResult(BaseModel):
    runs: int = Field(description="Runs that were not here.")
    runs_present: int = Field(description="Runs whose log was already here.")
    benchmarks: int = Field(description="New benchmark reports.")
    files: int
    bytes: int
    repeated: int = Field(description="Files already here with the same content.")
    different: list[str] = Field(description="Not copied, because another file has that name (the first ones).")
    n_different: int
    unplaced: list[str] = Field(description="Files of a run whose folder in logs/ the zip does not say (the first ones).")
    n_unplaced: int


def _result(r: ImportReport) -> ImportResult:
    return ImportResult(runs=len(r.runs), runs_present=r.runs_present, benchmarks=r.benchmarks, files=r.files,
                        bytes=r.bytes, repeated=r.repeated, different=r.different[:_SHOWN], n_different=len(r.different),
                        unplaced=r.unplaced[:_SHOWN], n_unplaced=len(r.unplaced))


def _upload_file(jobs_dir: Path) -> IO[bytes]:
    return tempfile.TemporaryFile(dir=jobs_dir)         # the disk of the project, not /tmp


@router.post("/runs/import", response_model=ImportResult, summary="Bring the runs of a zip into logs/",
             dependencies=[Depends(write_guard("import", content_types=(CONTENT_TYPE,)))],
             openapi_extra={"requestBody": {"required": True, "content": {
                 CONTENT_TYPE: {"schema": {"type": "string", "format": "binary"}}}}})
async def import_zip(request: Request, state: LaunchState = Depends(get_state),
                     store: RunStore = Depends(get_store)) -> ImportResult:
    """The body is the zip. Only the files a run writes are copied, each to its folder; one that is
    already there is never replaced. One import at a time."""
    if not _LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail=tr("Another import is going on: wait for it to end.",
                                                       "Hay otra importación en marcha: esperar a que termine."))
    try:
        state.jobs_dir.mkdir(parents=True, exist_ok=True)
        with await run_in_threadpool(_upload_file, state.jobs_dir) as upload:
            async for chunk in request.stream():
                await run_in_threadpool(upload.write, chunk)
            upload.seek(0)
            return _result(await run_in_threadpool(import_runs, upload, state.logs_dir))
    except BadArchive as err:
        raise HTTPException(status_code=422, detail=tr(
            "The zip could not be imported: {e}.", "No se pudo importar el zip: {e}.", e=err)) from err
    except OSError as err:
        raise HTTPException(status_code=507, detail=tr(
            "The files could not be written to disk: {e}", "No se pudieron escribir los ficheros en el disco: {e}",
            e=err.strerror or err)) from err
    finally:
        store.forget_list()             # also after a full disk: what was copied is there
        _LOCK.release()
