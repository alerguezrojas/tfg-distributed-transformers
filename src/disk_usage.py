"""Qué ocupa cada run en disco (logs y checkpoints) y borrado de sus checkpoints (sin torch ni web).

- **Tamaño = bloques reales** (``st_blocks * 512``) de los ficheros, sin contar las carpetas. Cada inodo
  cuenta una vez en los totales: ``paravit compact`` comparte ficheros entre runs con enlaces duros, y
  lo que un run comparte con otro se da aparte (``shared_bytes``).
- **Carpeta de checkpoints de un run:** ``<checkpoint.dir>/[<dataset>/]<modo>/<modelo>/<sello>/``. El
  ``checkpoint.dir`` sale del manifiesto solo si, relativo o absoluto, queda dentro de ``checkpoints/``;
  si no, ``checkpoints/<env>``. Nunca se sigue una ruta de fuera.
- **Ante la duda no se borra:** una carpeta que pueda ser de más de un run es compartida.
- **Enlaces simbólicos:** solo se siguen en el primer nivel de ``checkpoints/`` (en el PC del autor,
  ``local`` y ``runs`` apuntan a otro disco). Más abajo no se siguen ni se cuentan.
- **Borrar** quita, uno a uno, los ``.pt`` regulares de la carpeta de un run, y solo si coinciden en
  nombre y tamaño con los que se pidieron. Nunca un árbol, nunca nada de ``logs/``.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

CHECKPOINTS = "checkpoints"
_STAMP = re.compile(r"\d{8}_\d{6}")
_INSPECT = re.compile(r"^inspect_(\d{8}_\d{6})$")
Inode = tuple[int, int]


@dataclass(frozen=True)
class RunRef:
    """What is needed to find the files of a run."""

    key: str
    log_dir: Path                   # as found under <root>/logs
    stamp: str
    checkpoint_dir: str | None = None      # ``checkpoint.dir`` of its config, if recorded


@dataclass(frozen=True)
class CheckpointFile:
    name: str
    size: int


@dataclass
class RunDisk:
    logs_bytes: int = 0
    checkpoints_bytes: int = 0
    total_bytes: int = 0
    shared_bytes: int = 0           # part of the total that another name (another run) also holds
    freeable_bytes: int = 0         # what deleting ``files`` would give back
    files: list[CheckpointFile] = field(default_factory=list)   # the .pt that can be deleted
    leftovers: list[CheckpointFile] = field(default_factory=list)   # *.pt.tmp of a write cut halfway
    folder: Path | None = None      # resolved
    shared_folder: bool = False     # another run claims the same folder
    newest_mtime: float = 0.0


@dataclass(frozen=True)
class Unassigned:
    """Files under ``checkpoints/`` that could not be attributed to a run, by folder."""

    folder: str
    files: int
    bytes: int


@dataclass(frozen=True)
class Filesystem:
    paths: tuple[str, ...]          # which of logs/ and checkpoints/* live in it
    free_bytes: int
    total_bytes: int


@dataclass
class DiskScan:
    runs: dict[str, RunDisk]
    logs_bytes: int
    checkpoints_bytes: int
    total_bytes: int
    other_logs_bytes: int           # of logs/, what belongs to no run (benchmarks, notes...)
    unassigned: list[Unassigned]
    filesystems: list[Filesystem]


@dataclass(frozen=True)
class _File:
    path: str
    name: str
    inode: Inode
    blocks: int
    size: int
    nlink: int
    mtime: float


def _files_of(folder: str, names: Iterable[str]) -> list[_File]:
    out = []
    for name in names:
        path = os.path.join(folder, name)
        try:
            st = os.lstat(path)
        except OSError:             # it vanished meanwhile (a training writes and renames)
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        out.append(_File(path, name, (st.st_dev, st.st_ino), st.st_blocks * 512, st.st_size,
                         st.st_nlink, st.st_mtime))
    return out


def _inside(path: Path, other: Path) -> bool:
    return path == other or other in path.parents


def _checkpoint_roots(root: Path) -> tuple[dict[str, Path], list[_File]]:
    """First-level folders of ``checkpoints/`` by name, resolved, and the files loose in it. A link
    that leads to the project itself, above it or into ``logs/`` is left out."""
    base, logs, project = root / CHECKPOINTS, (root / "logs").resolve(), root.resolve()
    dirs: dict[str, Path] = {}
    loose: list[str] = []
    try:
        entries = sorted(os.scandir(base), key=lambda e: e.name)
    except OSError:
        return {}, []
    for entry in entries:
        if entry.is_dir():
            target = Path(entry.path).resolve()
            if not _inside(project, target) and not _inside(target, logs):
                dirs[entry.name] = target
        elif not entry.is_symlink():
            loose.append(entry.name)
    return dirs, _files_of(str(base.resolve()), loose)


def _inside_checkpoints(folder: str, roots: dict[str, Path]) -> tuple[str, tuple[str, ...]] | None:
    """``(first level, rest)`` of an absolute ``checkpoint.dir`` (``~`` as the manifest writes the
    home) if, resolved, it falls inside ``checkpoints/``."""
    try:
        path = Path(folder).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    for name, target in sorted(roots.items(), key=lambda kv: -len(kv[1].parts)):
        if _inside(path, target):
            return name, path.relative_to(target).parts
    return None


def _candidates(run: RunRef, logs: Path, roots: dict[str, Path]) -> list[tuple[str, tuple[str, ...]]]:
    """``(first level, rest)`` of the folders under ``checkpoints/`` where the run may have written."""
    try:
        env, *rel = run.log_dir.relative_to(logs).parts
    except ValueError:
        return []
    out = []
    if run.checkpoint_dir:
        parts = Path(run.checkpoint_dir).parts
        if run.checkpoint_dir.startswith(("/", "~")):
            found = _inside_checkpoints(run.checkpoint_dir, roots)
            if found:
                out.append((found[0], (*found[1], *rel, run.stamp)))
        elif len(parts) >= 2 and parts[0] == CHECKPOINTS and ".." not in parts:
            out.append((parts[1], (*parts[2:], *rel, run.stamp)))
    out.append((env, (*rel, run.stamp)))
    return out


def _claims(runs: Sequence[RunRef], logs: Path, roots: dict[str, Path],
            walked: dict[Path, list[_File]]) -> tuple[dict[Path, list[str]], set[Path]]:
    """Run folder to the runs whose it is, and the folders that more than one run could have written:
    those are nobody's to delete, whichever run looks like the owner. Membership in ``walked``
    means that no component below the first level is a link."""
    claims: dict[Path, list[str]] = {}
    could: dict[Path, set[str]] = {}
    for run in runs:
        found = [folder for first, rest in _candidates(run, logs, roots) if first in roots
                 for folder in (roots[first].joinpath(*rest),) if folder in walked]
        for folder in found:
            could.setdefault(folder, set()).add(run.key)
        if found:
            claims.setdefault(found[0], []).append(run.key)
    return claims, {folder for folder, keys in could.items() if len(keys) > 1}


def _log_owner(path: str, name: str, logs: str, own: dict[tuple[str, str], str],
               by_stamp: dict[str, list[str]]) -> str | None:
    """The run of a file of ``logs/``: by the ``inspect_<stamp>`` folder it is in or by the stamp of
    its name, as ``discover_runs`` attributes them."""
    parts = os.path.relpath(path, logs).split(os.sep)
    for i, part in enumerate(parts[:-1]):
        m = _INSPECT.match(part)
        if m:
            folder, stamp = os.path.join(logs, *parts[:i]), m.group(1)
            break
    else:
        m = _STAMP.search(name)
        if not m:
            return None
        folder, stamp = os.path.dirname(path), m.group(0)
    found = own.get((os.path.normpath(folder), stamp))
    same = by_stamp.get(stamp, [])
    return found or (same[0] if len(same) == 1 else None)


def _filesystems(root: Path, roots: dict[str, Path]) -> list[Filesystem]:
    found: dict[int, tuple[list[str], Path]] = {}
    for label, path in (("logs", root / "logs"), *((f"{CHECKPOINTS}/{n}", p) for n, p in roots.items())):
        try:
            dev = path.stat().st_dev
        except OSError:
            continue
        found.setdefault(dev, ([], path))[0].append(label)
    out = []
    for labels, path in found.values():
        usage = shutil.disk_usage(path)
        out.append(Filesystem(tuple(labels), usage.free, usage.total))
    return out


def scan(root: Path, runs: Sequence[RunRef]) -> DiskScan:
    """Measure ``<root>/logs`` and ``<root>/checkpoints`` and attribute them to ``runs``."""
    root = Path(root)
    logs = root / "logs"
    result = {r.key: RunDisk() for r in runs}
    held: dict[str, dict[Inode, list[_File]]] = {r.key: {} for r in runs}     # names per run and inode
    blocks_logs: dict[Inode, int] = {}
    blocks_ckpt: dict[Inode, int] = {}
    other: dict[Inode, int] = {}

    def give(key: str, f: _File, kind: str) -> None:
        run = result[key]
        names = held[key].setdefault(f.inode, [])
        if not names:
            setattr(run, kind, getattr(run, kind) + f.blocks)
            run.total_bytes += f.blocks
        names.append(f)
        run.newest_mtime = max(run.newest_mtime, f.mtime)

    own = {(os.path.normpath(r.log_dir), r.stamp): r.key for r in runs}
    by_stamp: dict[str, list[str]] = {}
    for r in runs:
        by_stamp.setdefault(r.stamp, []).append(r.key)
    for folder, _dirs, names in os.walk(logs):
        for f in _files_of(folder, names):
            blocks_logs[f.inode] = f.blocks
            key = _log_owner(f.path, f.name, str(logs), own, by_stamp)
            if key is None:
                other[f.inode] = f.blocks
            else:
                give(key, f, "logs_bytes")

    roots, loose = _checkpoint_roots(root)
    walked: dict[Path, list[_File]] = {}
    label: dict[Path, str] = {}
    for name, target in roots.items():
        for folder, _dirs, names in os.walk(target):
            path = Path(folder)
            if path not in walked:                  # two names of the same disk folder
                walked[path] = _files_of(folder, names)
                label[path] = Path(CHECKPOINTS, name, path.relative_to(target)).as_posix()
    claims, shared = _claims(runs, logs, roots, walked)

    unassigned: dict[str, dict[Inode, int]] = {}
    counts: dict[str, int] = {}
    if loose:
        walked[(root / CHECKPOINTS).resolve()] = loose
        label[(root / CHECKPOINTS).resolve()] = CHECKPOINTS
    for path, files in walked.items():
        top = next((p for p in (path, *path.parents) if p in claims), None)
        for f in files:
            blocks_ckpt[f.inode] = f.blocks
            if top is None:
                unassigned.setdefault(label[path], {})[f.inode] = f.blocks
                counts[label[path]] = counts.get(label[path], 0) + 1
            else:
                for key in claims[top]:
                    give(key, f, "checkpoints_bytes")

    for folder, keys in claims.items():
        for key in keys:
            run = result[key]
            run.folder, run.shared_folder = folder, folder in shared
            doomed: dict[Inode, list[_File]] = {}
            for f in walked[folder]:
                if f.name.endswith(".pt"):
                    doomed.setdefault(f.inode, []).append(f)
            run.files = sorted((CheckpointFile(f.name, f.size) for g in doomed.values() for f in g),
                               key=lambda c: c.name)
            run.leftovers = sorted((CheckpointFile(f.name, f.size) for f in walked[folder]
                                    if f.name.endswith(".pt.tmp")), key=lambda c: c.name)
            run.freeable_bytes = sum(g[0].blocks for g in doomed.values() if g[0].nlink <= len(g))

    for key, inodes in held.items():
        result[key].shared_bytes = sum(g[0].blocks for g in inodes.values() if g[0].nlink > len(g))

    return DiskScan(
        runs=result,
        logs_bytes=sum(blocks_logs.values()),
        checkpoints_bytes=sum(blocks_ckpt.values()),
        total_bytes=sum({**blocks_logs, **blocks_ckpt}.values()),
        other_logs_bytes=sum(other.values()),
        unassigned=sorted((Unassigned(folder, counts[folder], sum(inodes.values()))
                           for folder, inodes in unassigned.items()), key=lambda u: (-u.bytes, u.folder)),
        filesystems=_filesystems(root, roots))


# ── Deleting ──────────────────────────────────────────────────────────────────

class FilesChanged(Exception):
    """The checkpoints of the folder are no longer those that were asked to be deleted."""


class PartialDelete(Exception):
    """A deletion that stopped halfway: what is gone and what is still there."""

    def __init__(self, deleted: list[str], remaining: list[str]) -> None:
        super().__init__(f"deleted {deleted}, remaining {remaining}")
        self.deleted, self.remaining = deleted, remaining


def delete_checkpoints(folder: Path, expected: Sequence[CheckpointFile]) -> int:
    """Delete the regular ``.pt`` files of ``folder`` (the resolved run folder of :func:`scan`), one
    by one, only if they are exactly ``expected``; bytes given back. Nothing is deleted on a
    mismatch (:class:`FilesChanged`). Links, other files and subfolders stay. Raises ``OSError`` if
    nothing could be read and :class:`PartialDelete` if a file could not be deleted."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        found = {}
        for name in os.listdir(fd):
            if not name.endswith(".pt"):
                continue
            st = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                found[name] = st.st_size
        if not found or sorted((c.name, c.size) for c in expected) != sorted(found.items()):
            raise FilesChanged(str(folder))
        freed, deleted = 0, []
        for name in sorted(found):          # the names come from the folder, never from the caller
            try:
                st = os.stat(name, dir_fd=fd, follow_symlinks=False)
                os.unlink(name, dir_fd=fd)
            except OSError as err:
                left = [n for n in sorted(found) if n not in deleted and os.access(n, os.F_OK, dir_fd=fd)]
                raise PartialDelete(deleted, left) from err
            deleted.append(name)
            if st.st_nlink == 1:
                freed += st.st_blocks * 512
        return freed
    finally:
        os.close(fd)
