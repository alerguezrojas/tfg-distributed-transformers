"""Traer a ``logs/`` runs entrenados en otra máquina, desde un zip o una carpeta (sin torch).

Kaggle devuelve un zip con la salida del kernel y otra máquina, una carpeta. De ahí solo se copian los
ficheros que un run escribe (:func:`wanted`), en la carpeta que les toca en ``logs/``. Reglas:

- **Nada se sobrescribe.** Un fichero que ya está con el mismo contenido se cuenta como repetido; con
  otro contenido, se conserva el que hay y se dice cuál es. Si es el log el que difiere, no se copia nada
  de ese run: mezclaría los datos de dos.
- **Un run que ya está no entra otra vez**, aunque el zip lo traiga en otra carpeta: lo que le falte va a la
  que ya tiene.
- **El log va el último.** La web descubre un run por su ``train_*.log``: si la copia se corta, no queda
  un run a medias, y repetirla termina el trabajo.
- **Se conserva la fecha** de cada fichero: por ella se sabe si un run sin final sigue entrenando.
"""
from __future__ import annotations

import gzip
import json
import lzma
import os
import re
import shutil
import time
import uuid
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from src.data.cards import CARDS
from src.data.hf_store import is_hub
from src.log_storage import PACKED
from src.run_notes import BACKUP_NAME, FILE_NAME
from src.training.strategies import available_strategies

_STAMP = r"\d{8}_\d{6}"
_NAMES = re.compile(
    rf"(?:train_(?:deep_)?{_STAMP}\.log|run_{_STAMP}\.json|events_{_STAMP}\.jsonl(?:\.gz)?"
    rf"|(?:epoch|batch|perclass)_metrics_{_STAMP}\.csv|confusion_matrix_{_STAMP}\.csv"
    rf"|(?:[\w.-]+_)?(?:test|eval)_[\w.-]+\.csv|test_preds_{_STAMP}\.npz"
    rf"|benchmark_{_STAMP}\.(?:csv|log))")
_INSPECT = re.compile(rf"inspect_{_STAMP}")
_INSPECT_FILE = re.compile(r"[\w.-]+\.(?:npz|json|jpg|png)")
_PART = re.compile(r"[\w][\w.-]*")
_CHUNK = 1 << 20
_FREE_MARGIN = 1 << 30          # left free on the disk
IMPORTED_ENV = "imported"       # environment of a run whose archive does not say its own
BENCHMARK = "benchmark"
_MODES = frozenset(available_strategies())
_DEFAULT_DATASET = "bigearthnet"        # the only one without a folder of its own
_RESERVED = {FILE_NAME, BACKUP_NAME}    # the user's notes: never a folder
_DAMAGED = (zipfile.BadZipFile, zlib.error, lzma.LZMAError, EOFError, RuntimeError, NotImplementedError)


class BadArchive(ValueError):
    """The file cannot be read as a zip, or what it brings cannot be put in ``logs/``."""


@dataclass(frozen=True)
class Source:
    """A file of the zip or the folder: its path inside, size, date and how to open it."""

    parts: tuple[str, ...]
    size: int
    mtime: float
    crc: int | None             # of the zip's index; None in a folder
    member: zipfile.ZipInfo | Path

    @property
    def name(self) -> str:
        return self.parts[-1]


@dataclass
class ImportReport:
    runs: list[str] = field(default_factory=list)           # logs copied, relative to logs/
    runs_present: int = 0                                   # logs that were already here
    benchmarks: int = 0
    files: int = 0
    bytes: int = 0
    repeated: int = 0
    different: list[str] = field(default_factory=list)      # not copied: another file has that name
    unplaced: list[str] = field(default_factory=list)       # files of a run whose folder is unknown
    ignored: int = 0                                        # not files of a run


def wanted(parts: tuple[str, ...]) -> bool:
    """Whether it is one of the files a run writes."""
    if len(parts) >= 2 and _INSPECT.fullmatch(parts[-2]):
        return _INSPECT_FILE.fullmatch(parts[-1]) is not None
    return _NAMES.fullmatch(parts[-1]) is not None


def _folder(parts: tuple[str, ...]) -> tuple[str, ...] | None:
    """The folder under ``logs/`` a path says: what follows its last ``logs``, or, in a zip made from
    inside, what goes from the environment to the model. ``None`` if it says neither."""
    folder = parts[:-1]
    if "logs" in folder:
        inside = folder[len(folder) - folder[::-1].index("logs"):]
        return inside or None
    for i in range(len(folder) - 1, 0, -1):         # from the end: a folder above may be called like a mode
        if folder[i] == BENCHMARK:
            return folder[i - 1:]
        if folder[i] in _MODES and len(folder) > i + 1:
            # {env}/{mode}/{model} or {env}/{dataset}/{mode}/{model}
            if folder[i - 1] not in CARDS and not is_hub(folder[i - 1]):
                return folder[i - 1:]
            return folder[i - 2:] if i >= 2 else (IMPORTED_ENV, *folder)
    return None


def _from_manifest(data: bytes) -> tuple[str, ...] | None:
    """The folder of a loose run, from its ``run_*.json``."""
    try:
        m = json.loads(data)
        mode, model, dataset = m["mode"], m["model"], m.get("dataset")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    middle = (dataset,) if dataset and dataset != _DEFAULT_DATASET else ()
    folder = (IMPORTED_ENV, *middle, mode, model)
    return folder if all(isinstance(p, str) for p in folder) else None


def _run_folder(parts: tuple[str, ...]) -> tuple[str, ...]:
    """Where the run of a file is inside the archive (an inspection file sits one level down)."""
    return parts[:-2] if len(parts) >= 2 and _INSPECT.fullmatch(parts[-2]) else parts[:-1]


# ── The two kinds of source ─────────────────────────────────────────────────────────────────

class _Zip:
    def __init__(self, file: BinaryIO | Path) -> None:
        try:
            self.zip = zipfile.ZipFile(file)
        except (*_DAMAGED, OSError, ValueError) as exc:
            raise BadArchive(str(exc)) from exc

    def sources(self) -> Iterator[Source]:
        for info in self.zip.infolist():
            if not info.is_dir():
                yield Source(PurePosixPath(info.filename.replace("\\", "/")).parts, info.file_size,
                             _zip_date(info), info.CRC, info)

    def open(self, source: Source) -> BinaryIO:
        return self.zip.open(source.member)

    def close(self) -> None:
        self.zip.close()


class _Folder:
    def __init__(self, folder: Path) -> None:
        self.folder = folder.resolve()
        # What is above the folder given only counts if it is inside a logs/: it may be the one of a model.
        self.above = self.folder.parts[1:-1] if "logs" in self.folder.parts[:-1] else ()

    def sources(self) -> Iterator[Source]:
        for path in sorted(self.folder.rglob("*")):
            if path.is_file() and not path.is_symlink():
                st = path.stat()
                yield Source((*self.above, self.folder.name, *path.relative_to(self.folder).parts), st.st_size, st.st_mtime, None, path)

    def open(self, source: Source) -> BinaryIO:
        return source.member.open("rb")

    def close(self) -> None:
        """Nothing stays open."""


def _zip_date(info: zipfile.ZipInfo) -> float:
    try:
        return min(time.mktime((*info.date_time, 0, 0, -1)), time.time())
    except (ValueError, OverflowError):
        return time.time()


@contextmanager
def _opened(origin: BinaryIO | Path) -> Iterator[_Zip | _Folder]:
    archive = _Folder(origin) if isinstance(origin, Path) and origin.is_dir() else _Zip(origin)
    try:
        yield archive
    finally:
        archive.close()


# ── Copying ─────────────────────────────────────────────────────────────────────────────────

@contextmanager
def _reading(archive: _Zip | _Folder, source: Source) -> Iterator[BinaryIO]:
    """The file open; :class:`BadArchive` if it is damaged, encrypted or packed in an unknown way."""
    try:
        with archive.open(source) as file:
            yield file
    except _DAMAGED as exc:
        raise BadArchive(f"{source.name}: {exc}") from exc


def _crc(file: BinaryIO | gzip.GzipFile) -> int:
    crc = 0
    while chunk := file.read(_CHUNK):
        crc = zlib.crc32(chunk, crc)
    return crc


def _same(archive: _Zip | _Folder, source: Source, dest: Path) -> bool:
    if dest.stat().st_size != source.size:
        return False
    with dest.open("rb") as mine:
        crc = _crc(mine)
    if source.crc is not None:
        return crc == source.crc
    with _reading(archive, source) as theirs:
        return crc == _crc(theirs)


def _plain_crc(file: BinaryIO, name: str) -> int | None:
    """Of the events themselves, compressed or not; ``None`` if they cannot be read."""
    try:
        return _crc(gzip.GzipFile(fileobj=file)) if name.endswith(PACKED) else _crc(file)
    except (gzip.BadGzipFile, zlib.error, EOFError):
        return None


def _same_events(archive: _Zip | _Folder, source: Source, mine: Path) -> bool:
    with mine.open("rb") as f:
        crc = _plain_crc(f, mine.name)
    with _reading(archive, source) as theirs:
        return crc is not None and crc == _plain_crc(theirs, source.name)


def _other_form(dest: Path) -> Path | None:
    """The same events compressed, or not (``paravit compact`` keeps one of the two)."""
    if not dest.name.startswith("events_"):
        return None
    return dest.with_name(dest.name.removesuffix(PACKED) if dest.name.endswith(PACKED) else dest.name + PACKED)


def _copy(archive: _Zip | _Folder, source: Source, dest: Path) -> None:
    """Whole or not at all, and never over another file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = dest.with_name(f".import_{uuid.uuid4().hex}")
    try:
        with name.open("xb") as out, _reading(archive, source) as src:
            shutil.copyfileobj(src, out, _CHUNK)
        os.utime(name, (source.mtime, source.mtime))
        if dest.exists():
            raise FileExistsError(dest)
        os.replace(name, dest)
    finally:
        name.unlink(missing_ok=True)


_Manifests = dict[tuple[tuple[str, ...], str], tuple[str, ...] | None]


def _manifest_folders(archive: _Zip | _Folder, found: list[Source]) -> _Manifests:
    """The folder that the manifest of each run gives, for the runs whose path does not say it."""
    folders: _Manifests = {}
    for s in found:
        if s.name.startswith("run_") and s.size < _CHUNK and _folder(s.parts) is None:
            with _reading(archive, s) as f:
                folders[s.parts[:-1], s.name[4:19]] = _from_manifest(f.read())
    return folders


def _folder_by_manifest(s: Source, manifests: _Manifests) -> tuple[str, ...] | None:
    folder = manifests.get((_run_folder(s.parts), _stamp(s)))
    if folder is not None and len(s.parts) > 1 and _INSPECT.fullmatch(s.parts[-2]):
        return (*folder, s.parts[-2])
    return folder


def _place(archive: _Zip | _Folder, report: ImportReport) -> _Placed:
    """Each wanted file with its path under ``logs/``, the logs last."""
    found: list[Source] = []
    for source in archive.sources():
        if not source.parts or not wanted(source.parts):
            report.ignored += 1
        else:
            found.append(source)
    manifests = _manifest_folders(archive, found)
    placed = []
    for s in found:
        folder = _folder(s.parts) or _folder_by_manifest(s, manifests)
        if folder is None or folder[0] in _RESERVED or not all(_PART.fullmatch(p) for p in folder):
            report.unplaced.append("/".join(s.parts))
        else:
            placed.append((s, (*folder, s.name)))
    return sorted(placed, key=lambda p: (p[0].name.startswith("train_"), p[1]))


_Placed = list[tuple[Source, tuple[str, ...]]]


def _stamp(source: Source) -> str:
    found = re.search(_STAMP, "/".join(source.parts[-2:]))
    return found.group() if found else ""


_Run = tuple[tuple[str, ...], str]          # its folder and its stamp


def _already_here(archive: _Zip | _Folder, placed: _Placed, root: Path) -> tuple[dict[_Run, tuple[str, ...]], set[_Run]]:
    """By the log: the runs that are here in another folder (and which), and the ones that are here
    with a different log."""
    here: dict[str, list[Path]] = {}
    for path in root.rglob("train_*.log"):
        here.setdefault(path.name, []).append(path)
    moved: dict[_Run, tuple[str, ...]] = {}
    mixed: set[_Run] = set()
    for source, rel in placed:
        known = here.get(source.name, []) if source.name.startswith("train_") else []
        run = (_run_folder(rel), _stamp(source))
        dest = root.joinpath(*rel)
        if dest in known:
            if not _same(archive, source, dest):
                mixed.add(run)
        elif twin := next((p for p in known if _same(archive, source, p)), None):
            moved[run] = twin.parent.relative_to(root).parts
    return moved, mixed


def _settle(archive: _Zip | _Folder, placed: _Placed, root: Path, report: ImportReport) -> _Placed:
    """``placed`` against the runs that are already here: one that is in another folder keeps that one,
    and of one whose log is different nothing is copied."""
    moved, mixed = _already_here(archive, placed, root)
    out = []
    for source, rel in placed:
        run = (_run_folder(rel), _stamp(source))
        if run in mixed:
            report.different.append("/".join(rel))
            report.runs_present += source.name.startswith("train_")
        else:
            out.append((source, (*moved[run], *rel[len(run[0]):]) if run in moved else rel))
    return out


def import_runs(origin: BinaryIO | Path, logs_root: Path) -> ImportReport:
    """Copy into ``logs_root`` the runs of a zip (a path or an open file) or a folder. Raises
    :class:`BadArchive` when it cannot be read or what it brings cannot be put there."""
    logs_root = Path(logs_root)
    report = ImportReport()
    with _opened(origin) as archive:
        placed = _place(archive, report)
        logs_root.mkdir(parents=True, exist_ok=True)
        root = logs_root.resolve()
        placed = [p for p in _settle(archive, placed, root, report) if root.joinpath(*p[1]) != p[0].member]
        if sum(s.size for s, _ in placed) > shutil.disk_usage(root).free - _FREE_MARGIN:
            raise BadArchive("not enough free space on the disk")
        for _, rel in placed:
            if not root.joinpath(*rel).resolve().is_relative_to(root):
                raise BadArchive(f"logs/{rel[0]} has a link to a folder outside logs/, and nothing is written there")
        for source, rel in placed:
            _bring(archive, source, root, rel, report)
    return report


def _bring(archive: _Zip | _Folder, source: Source, root: Path, rel: tuple[str, ...], report: ImportReport) -> None:
    """Copy one file, unless it is already here, and count it."""
    dest = root.joinpath(*rel)
    is_log = source.name.startswith("train_")
    other = _other_form(dest)
    mine = next((p for p in (dest, other) if p is not None and p.exists()), None)
    if mine is not None:
        if (mine == dest and _same(archive, source, dest)) or (other is not None and _same_events(archive, source, mine)):
            report.repeated += 1
        else:
            report.different.append("/".join(rel))
        report.runs_present += is_log
        return
    _copy(archive, source, dest)
    report.files += 1
    report.bytes += source.size
    if is_log:
        report.runs.append("/".join(rel))
    elif source.name.startswith("benchmark_") and source.name.endswith(".csv"):
        report.benchmarks += 1
