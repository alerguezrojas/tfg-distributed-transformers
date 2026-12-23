"""Espacio en disco: qué ocupa cada run y borrar sus checkpoints (docs/web_v2.md, "Espacio")."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from src import disk_usage
from src.api.launch_routes import LaunchState, get_state, get_store, write_guard
from src.api.service import RunStore
from src.i18n import tr
from src.jobs import runner
from src.log_storage import compact
from src.run_manifest import read_manifest
from src.runs.run_registry import RunInfo

router = APIRouter(prefix="/api", tags=["disk"])

QUIET_S = 3600.0            # a run written less than this ago may not be over

Blocked = Literal["running", "recent", "shared", "job_unknown"]


class DiskFile(BaseModel):
    name: str = Field(max_length=255)
    size: int = Field(ge=0)


class DiskRun(BaseModel):
    id: str
    title: str
    dataset: str
    env: str
    state: str
    state_label: str
    epochs_done: int
    planned_epochs: int | None
    logs_bytes: int
    checkpoints_bytes: int
    total_bytes: int
    shared_bytes: int = Field(description="Part of the total that another run also holds (hard links).")
    freeable_bytes: int = Field(description="What deleting ``files`` would give back.")
    files: list[DiskFile] = Field(description="The ``.pt`` of the run's checkpoint folder.")
    leftovers: list[DiskFile] = Field(description="``.pt.tmp`` of a write cut halfway; never deleted here.")
    blocked: Blocked | None = Field(description="Why its checkpoints cannot be deleted now.")


class DiskUnassigned(BaseModel):
    folder: str
    files: int
    bytes: int


class DiskFilesystem(BaseModel):
    paths: list[str]
    free_bytes: int
    total_bytes: int


class DiskView(BaseModel):
    """Sizes are the blocks the files take on disk (not their length); each file counts once."""

    logs_bytes: int
    checkpoints_bytes: int
    total_bytes: int
    other_logs_bytes: int = Field(description="Of ``logs_bytes``, what is attributed to no run.")
    runs: list[DiskRun]
    unassigned: list[DiskUnassigned] = Field(description="Under ``checkpoints/`` and attributed to no run.")
    filesystems: list[DiskFilesystem]


class DiskCompact(BaseModel):
    freed_bytes: int = Field(description="What ``paravit compact`` would give back now.")


class DeleteBody(BaseModel):
    run_id: str = Field(max_length=64)
    files: list[DiskFile] = Field(min_length=1, max_length=1000, description="The files the user saw.")


class Deleted(BaseModel):
    freed_bytes: int


def get_lock(request: Request) -> threading.Lock:
    return request.app.state.disk_lock


def _manifest(run: RunInfo) -> dict:
    return (read_manifest(run.manifest_path) or {}) if run.manifest_path else {}


def _ref(run: RunInfo) -> disk_usage.RunRef:
    config = _manifest(run).get("config")
    checkpoint = config.get("checkpoint") if isinstance(config, dict) else None
    folder = checkpoint.get("dir") if isinstance(checkpoint, dict) else None
    return disk_usage.RunRef(run.run_id, run.log_path.parent, run.timestamp,
                             folder if isinstance(folder, str) else None)


def _scan(store: RunStore) -> tuple[list[RunInfo], disk_usage.DiskScan]:
    runs = store.runs()
    return runs, disk_usage.scan(store.root, [_ref(r) for r in runs])


def _job_blocks(job: str, jobs_dir: Path) -> Blocked | None:
    """Whether the job that wrote the run stops the deletion. A job of this machine whose state
    cannot be read (an odd id, a broken ``job.json``) does; one that is not here does not."""
    try:
        if runner.status(job, jobs_dir) == runner.RUNNING:
            return "running"                    # its process may still be evaluating
        if runner.job_dir(job, jobs_dir).is_dir() and runner.load(job, jobs_dir) is None:
            return "job_unknown"
    except (ValueError, TypeError):
        return "job_unknown"
    return None


def _blocked(run: RunInfo, disk: disk_usage.RunDisk, state: str, jobs_dir: Path) -> Blocked | None:
    if state in ("running", "waiting"):
        return "running"
    job = _manifest(run).get("job_id")
    if job is not None:
        found = _job_blocks(job, jobs_dir) if isinstance(job, str) else "job_unknown"
        if found:
            return found
    if disk.shared_folder:
        return "shared"
    return "recent" if time.time() - disk.newest_mtime < QUIET_S else None


@router.get("/disk", response_model=DiskView, summary="What each run takes on disk")
def disk_view(store: RunStore = Depends(get_store), state: LaunchState = Depends(get_state)) -> DiskView:
    """Logs and checkpoints of every run, the totals and the free space. The files are measured on
    every call (0.35 s with 277 runs and 72 GB, so nothing is cached)."""
    runs, scan = _scan(store)
    out = []
    for run in runs:
        disk = scan.runs[run.run_id]
        row = store.row(run)
        out.append(DiskRun(
            id=run.run_id, title=row.title, dataset=row.dataset, env=row.env, state=row.state, state_label=row.state_label,
            epochs_done=row.epochs_done, planned_epochs=row.planned_epochs,
            logs_bytes=disk.logs_bytes, checkpoints_bytes=disk.checkpoints_bytes,
            total_bytes=disk.total_bytes, shared_bytes=disk.shared_bytes, freeable_bytes=disk.freeable_bytes,
            files=[DiskFile(name=f.name, size=f.size) for f in disk.files],
            leftovers=[DiskFile(name=f.name, size=f.size) for f in disk.leftovers],
            blocked=_blocked(run, disk, row.state, state.jobs_dir) if disk.files else None))
    return DiskView(
        logs_bytes=scan.logs_bytes, checkpoints_bytes=scan.checkpoints_bytes, total_bytes=scan.total_bytes,
        other_logs_bytes=scan.other_logs_bytes, runs=out,
        unassigned=[DiskUnassigned(folder=u.folder, files=u.files, bytes=u.bytes) for u in scan.unassigned],
        filesystems=[DiskFilesystem(paths=list(f.paths), free_bytes=f.free_bytes, total_bytes=f.total_bytes)
                     for f in scan.filesystems])


@router.get("/disk/compact", response_model=DiskCompact, summary="What compacting logs/ would free")
def disk_compact(store: RunStore = Depends(get_store)) -> DiskCompact:
    """A dry run of ``paravit compact``: nothing is written. Apart from ``/disk`` because it
    reads the files, which takes long while there is much to compact."""
    return DiskCompact(freed_bytes=max(0, compact(store.root / "logs", dry_run=True).freed))


def _changed() -> HTTPException:
    return HTTPException(status_code=409, detail=tr(
        "The checkpoints of this run are no longer those that were shown, so nothing was deleted.",
        "Los checkpoints de este run ya no son los que se mostraban, así que no se ha borrado nada."))


_REASONS = {
    "running": ("The run is in progress.", "El run está en marcha."),
    "recent": ("The run wrote less than an hour ago.", "El run escribió hace menos de una hora."),
    "shared": ("Another run uses the same checkpoint folder.", "Otro run usa la misma carpeta de checkpoints."),
    "job_unknown": ("The state of the job that wrote the run cannot be read.",
                    "No se puede leer el estado del trabajo que escribió el run."),
}


@router.post("/disk/checkpoints/delete", response_model=Deleted, summary="Delete the checkpoints of a run",
             dependencies=[Depends(write_guard("disk-delete"))])
def delete_checkpoints(body: DeleteBody, store: RunStore = Depends(get_store),
                       lock: threading.Lock = Depends(get_lock),
                       state: LaunchState = Depends(get_state)) -> Deleted:
    """Deletes, one by one and for good, the ``.pt`` of one run's checkpoint folder, if the run is
    over and the files are still those listed (else 409). Nothing under ``logs/`` is touched."""
    with lock:              # one deletion at a time
        run = store.get(body.run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=tr("Run not found", "Run no encontrado"))
        _, scan = _scan(store)
        disk = scan.runs[run.run_id]
        blocked = _blocked(run, disk, store.summary(run).state, state.jobs_dir)
        if disk.folder is None or not disk.files:
            raise _changed()
        if blocked:
            raise HTTPException(status_code=409, detail=tr(*_REASONS[blocked]))
        try:
            freed = disk_usage.delete_checkpoints(
                disk.folder, [disk_usage.CheckpointFile(f.name, f.size) for f in body.files])
        except disk_usage.FilesChanged as err:
            raise _changed() from err
        except disk_usage.PartialDelete as err:
            none = tr("none", "ninguno")
            raise HTTPException(status_code=500, detail=tr(
                "The deletion stopped halfway. Deleted: {deleted}. Still there: {remaining}.",
                "El borrado se quedó a medias. Borrados: {deleted}. Siguen en disco: {remaining}.",
                deleted=", ".join(err.deleted) or none, remaining=", ".join(err.remaining) or none)) from err
        except OSError as err:
            raise HTTPException(status_code=500, detail=tr(
                "The checkpoint folder could not be read, so nothing was deleted.",
                "No se pudo leer la carpeta de checkpoints, así que no se ha borrado nada.")) from err
    return Deleted(freed_bytes=freed)
