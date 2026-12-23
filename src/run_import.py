"""Traer a ``logs/`` runs entrenados en otra máquina, desde un zip o una carpeta (sin torch).

Kaggle devuelve un zip con la salida del kernel y otra máquina, una carpeta. De ahí solo se copian los
ficheros que un run escribe (:func:`wanted`), en la carpeta que les toca en ``logs/``. Reglas:

- **Nada se sobrescribe.** Un fichero que ya está con el mismo contenido se cuenta como repetido; con
  otro contenido, se conserva el que hay y se dice cuál es.
- **El log va el último.** La web descubre un run por su ``train_*.log``: si la copia se corta, no queda
  un run a medias, y repetirla termina el trabajo.
- **Se conserva la fecha** de cada fichero: por ella se sabe si un run sin final sigue entrenando.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from src.data.cards import CARDS
from src.log_storage import PACKED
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


class BadArchive(ValueError):
    """The file cannot be read as a zip, or there is no room for what it brings."""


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
    for i, part in enumerate(folder):
        if part == BENCHMARK and i >= 1:
            return folder[i - 1:]
        if part in _MODES and i >= 1 and len(folder) > i + 1:
            # {env}/{mode}/{model} or {env}/{dataset}/{mode}/{model}
            start = i - 2 if i >= 2 and folder[i - 1] in CARDS else i - 1
            return folder[start:]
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
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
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

    def sources(self) -> Iterator[Source]:
        for path in sorted(self.folder.rglob("*")):
            if path.is_file() and not path.is_symlink():
                st = path.stat()
                # The whole path: the folder given may be the one of a model, inside logs/.
                yield Source(path.parts[1:], st.st_size, st.st_mtime, None, path)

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

def _crc(file: BinaryIO) -> int:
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
    with archive.open(source) as theirs:
        return crc == _crc(theirs)


def _other_form(dest: Path) -> Path | None:
    """The same events compressed, or not (``paravit compact`` keeps one of the two)."""
    if not dest.name.startswith("events_"):
        return None
    return dest.with_name(dest.name.removesuffix(PACKED) if dest.name.endswith(PACKED) else dest.name + PACKED)


def _copy(archive: _Zip | _Folder, source: Source, dest: Path) -> None:
    """Whole or not at all, and never over another file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=".import_")
    try:
        with os.fdopen(fd, "wb") as out, archive.open(source) as src:
            shutil.copyfileobj(src, out, _CHUNK)
        os.chmod(name, 0o644)
        os.utime(name, (source.mtime, source.mtime))
        if dest.exists():
            raise FileExistsError(dest)
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def _place(archive: _Zip | _Folder, report: ImportReport) -> list[tuple[Source, tuple[str, ...]]]:
    """Each wanted file with its path under ``logs/``, the logs last."""
    found: list[Source] = []
    for source in archive.sources():
        if not source.parts or not wanted(source.parts):
            report.ignored += 1
        else:
            found.append(source)
    # A run whose folder the archive does not say: from its manifest, by folder and stamp.
    manifests = {}
    for s in found:
        if s.name.startswith("run_") and s.size < _CHUNK and _folder(s.parts) is None:
            with archive.open(s) as f:
                manifests[s.parts[:-1], s.name[4:19]] = _from_manifest(f.read())
    placed = []
    for s in found:
        folder = _folder(s.parts)
        if folder is None:
            stamp = re.search(_STAMP, "/".join(s.parts[-2:]))
            folder = manifests.get((_run_folder(s.parts), stamp.group() if stamp else ""))
            if folder is not None and _INSPECT.fullmatch(s.parts[-2] if len(s.parts) > 1 else ""):
                folder = (*folder, s.parts[-2])
        if folder is None or not all(_PART.fullmatch(p) for p in folder):
            report.unplaced.append("/".join(s.parts))
        else:
            placed.append((s, (*folder, s.name)))
    return sorted(placed, key=lambda p: (p[0].name.startswith("train_"), p[1]))


def import_runs(origin: BinaryIO | Path, logs_root: Path) -> ImportReport:
    """Copy into ``logs_root`` the runs of a zip (a path or an open file) or a folder. Raises
    :class:`BadArchive` when it cannot be read or does not fit on the disk."""
    logs_root = Path(logs_root)
    report = ImportReport()
    with _opened(origin) as archive:
        placed = _place(archive, report)
        logs_root.mkdir(parents=True, exist_ok=True)
        root = logs_root.resolve()
        if sum(s.size for s, _ in placed) > shutil.disk_usage(root).free - _FREE_MARGIN:
            raise BadArchive("not enough free space on the disk")
        for source, rel in placed:
            dest = root.joinpath(*rel)
            if not dest.resolve().is_relative_to(root) or dest == source.member:
                report.ignored += 1
                continue
            is_log = source.name.startswith("train_")
            other = _other_form(dest)
            if dest.exists() or (other is not None and other.exists()):
                same = not dest.exists() or _same(archive, source, dest)
                report.repeated += same
                if not same:
                    report.different.append("/".join(rel))
                report.runs_present += is_log
                continue
            try:
                _copy(archive, source, dest)
            except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, NotImplementedError) as exc:
                raise BadArchive(f"{source.name}: {exc}") from exc        # damaged, encrypted...
            report.files += 1
            report.bytes += source.size
            if is_log:
                report.runs.append("/".join(rel))
            elif source.name.startswith("benchmark_") and source.name.endswith(".csv"):
                report.benchmarks += 1
    return report
