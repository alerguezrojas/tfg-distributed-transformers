"""Cómo se guardan en disco los ficheros grandes de un run, y cómo se leen (sin torch).

Un run escribe sus eventos en ``events_<sello>.jsonl`` y, con ``--monitor`` o ``--xray``, una carpeta
``inspect_<sello>/``. Mientras entrena nada cambia. Cuando esos ficheros llevan un día quietos,
:func:`compact` los guarda mejor **sin perder un byte**:

- los eventos de un run terminado pasan a ``events_<sello>.jsonl.gz`` (la cuarta parte). El original
  solo se quita después de releer del disco el comprimido y ver que da lo mismo. Sin ``run_end`` se
  quedan como están: puede ser la copia a medias de un run del clúster, que ``paravit sync`` completará;
- los ficheros idénticos de las carpetas de inspección (las miniaturas del conjunto que sigue el
  monitor se repiten en cada run del mismo dataset) comparten una sola copia mediante enlaces duros:
  cada run conserva su fichero, con su nombre y en su sitio. Quien reescriba uno debe hacerlo con un
  temporal y ``os.replace``: escribir encima cambiaría también el de los demás.

Los lectores no distinguen un formato del otro: buscan los eventos con :func:`event_files` o
:func:`stored`, los abren con :func:`open_events` y miden su contenido con :func:`content_size`.
"""
from __future__ import annotations

import filecmp
import gzip
import hashlib
import io
import os
import re
import time
import zlib
from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

PACKED = ".gz"
MIN_AGE_S = 24 * 3600.0         # nothing written for this long: the run is over
MAX_PACK_BYTES = 256 << 20      # a packed file is unpacked in memory: larger ones stay as they are
_TAIL_BYTES = _HEAD_BYTES = 64 << 10
_TMP = re.compile(r"^\.(?:events_.+\.jsonl\.gz|.+\.npz)\.\d+\.tmp$")        # the names of this module
_RUN_END = re.compile(rb'"type": ?"run_end"')
_EVENTS = re.compile(r"^events_.+\.jsonl(?:\.gz)?$")


# ── Reading ───────────────────────────────────────────────────────────────────

def is_packed(path: Path | str) -> bool:
    return str(path).endswith(PACKED)


def plain_name(path: Path) -> Path:
    """``events_X.jsonl`` for either form of the file."""
    return path.with_name(path.name.removesuffix(PACKED))


def stored(path: Path | str) -> Path:
    """The form of an events file that is on disk: the packed one if it exists (it is only written
    once complete), else ``path`` without ``.gz``. The file may have been packed since it was found.
    Any other file is returned as it is."""
    path = Path(path)
    if not _EVENTS.match(path.name):
        return path
    plain = plain_name(path)
    packed = plain.with_name(plain.name + PACKED)
    return packed if packed.is_file() else plain


def event_files(folder: Path, stamp: str = "*", recursive: bool = True) -> list[Path]:
    """The events files under ``folder`` (of one ``stamp``, if given), sorted, one per run."""
    pattern = f"events_{stamp}.jsonl*"
    found = folder.rglob(pattern) if recursive else folder.glob(pattern)
    return sorted({stored(p) for p in found if _EVENTS.match(p.name)})


@lru_cache(maxsize=1)               # the live console reads one file in pieces, many times
def _unpacked(path: Path, _mtime_ns: int, size: int) -> bytes:
    if not size:
        raise OSError(f"{path.name}: empty gzip file")
    try:
        return gzip.decompress(path.read_bytes())
    except (EOFError, zlib.error) as exc:           # BadGzipFile already is an OSError
        raise OSError(f"{path.name}: damaged gzip file ({exc})") from exc


def open_events(path: Path | str) -> BinaryIO:
    """An events file open for reading bytes, packed or not. Raises ``OSError`` as ``open`` does."""
    path = stored(path)
    if not is_packed(path):
        return path.open("rb")
    st = path.stat()
    return io.BytesIO(_unpacked(path, st.st_mtime_ns, st.st_size))


def first_line(path: Path | str) -> bytes:
    """The first line of an events file, without unpacking the rest. Raises ``OSError``."""
    path = stored(path)
    try:
        with (gzip.open(path) if is_packed(path) else path.open("rb")) as f:
            return f.readline()
    except (EOFError, zlib.error) as exc:
        raise OSError(f"{path.name}: damaged gzip file ({exc})") from exc


@lru_cache(maxsize=4096)            # a few KB per run: the lists ask for every run each few seconds
def _packed_tail(path: Path, mtime_ns: int, size: int, n: int) -> bytes:
    return gzip.decompress(path.read_bytes())[-n:] if size else b""


def _tail_of(path: Path, n: int) -> bytes:
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - n))
        return f.read()


def read_tail(path: Path | str, n: int) -> bytes:
    """The last ``n`` bytes of the content of an events file. Raises ``OSError``."""
    path = stored(path)
    if is_packed(path):
        st = path.stat()
        try:
            return _packed_tail(path, st.st_mtime_ns, st.st_size, n)
        except (EOFError, zlib.error) as exc:
            raise OSError(f"{path.name}: damaged gzip file ({exc})") from exc
    return _tail_of(path, n)


def read_event_text(path: Path | str) -> str:
    with open_events(path) as f:
        return f.read().decode("utf-8")


def content_size(path: Path | str) -> int:
    """Bytes of the content: of a packed file, the size gzip notes at its end. Raises ``OSError``."""
    path = stored(path)
    if not is_packed(path):
        return path.stat().st_size
    with path.open("rb") as f:
        if f.seek(0, os.SEEK_END) < 18:             # smaller than an empty gzip file
            raise OSError(f"{path.name}: damaged gzip file")
        f.seek(-4, os.SEEK_END)
        return int.from_bytes(f.read(4), "little")


# ── Compacting ────────────────────────────────────────────────────────────────

@dataclass
class CompactReport:
    """What :func:`compact` did (or would do): files and bytes given back to the disk."""

    packed: int = 0
    packed_bytes: int = 0
    linked: int = 0
    linked_bytes: int = 0
    skipped: list[str] = field(default_factory=list)

    @property
    def freed(self) -> int:
        return self.packed_bytes + self.linked_bytes


def write_packed(target: Path, raw: bytes, like: os.stat_result) -> None:
    """``raw`` as the gzip file ``target``, atomically, with the dates and permissions of ``like``.
    What reached the disk is read back and compared before it takes its name."""
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(gzip.compress(raw, 9, mtime=0))
            f.flush()
            os.fsync(f.fileno())
        if gzip.decompress(tmp.read_bytes()) != raw:
            raise OSError(f"{target.name}: the packed copy does not match")
        os.chmod(tmp, like.st_mode & 0o777)
        os.utime(tmp, ns=(like.st_atime_ns, like.st_mtime_ns))
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _finished(path: Path) -> bool:
    """Whether a ``run_end`` is among the last events of this very file, packed copy or not."""
    try:
        return _RUN_END.search(_tail_of(path, _TAIL_BYTES)) is not None
    except OSError:
        return False


def _pack(path: Path, dry_run: bool) -> int:
    """Pack one events file; bytes saved. Raises ``OSError`` and leaves the original on any doubt."""
    before = path.stat()
    if before.st_size > MAX_PACK_BYTES:
        raise OSError(f"over {MAX_PACK_BYTES >> 20} MB")
    raw = path.read_bytes()
    target = path.with_name(path.name + PACKED)
    wrote = False
    if target.exists():             # an interrupted pass left both
        with open_events(target) as f:
            if not f.read().startswith(raw):
                raise OSError("its packed copy has other content")
        saved = before.st_size
    elif dry_run:
        return before.st_size - len(gzip.compress(raw, 9, mtime=0))
    else:
        write_packed(target, raw, before)
        wrote = True
        saved = before.st_size - target.stat().st_size
    if dry_run:
        return saved
    now = path.stat()
    if (now.st_mtime_ns, now.st_size) != (before.st_mtime_ns, before.st_size):
        if wrote:                   # somebody is still writing it
            target.unlink()
        raise OSError("it changed meanwhile")
    path.unlink()
    return saved


def _split(groups: list[list[Path]], key: Callable[[Path], Hashable],
           skipped: list[str]) -> list[list[Path]]:
    """Each group divided by ``key``; a part that already is one copy is dropped."""
    out = []
    for group in groups:
        parts: dict[Hashable, list[Path]] = defaultdict(list)
        for path in group:
            try:
                parts[key(path)].append(path)
            except OSError as exc:                  # unreadable, or it vanished
                skipped.append(f"{path}: {exc}")
        out += [part for part in parts.values() if len({p.stat().st_ino for p in part}) > 1]
    return out


def _device_and_size(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_dev, st.st_size


def _digest(path: Path, n: int = -1) -> str:
    with path.open("rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def _repeated(files: list[Path], skipped: list[str]) -> list[list[Path]]:
    """Groups of names with the same content that do not share one copy yet. The first of each group
    is the one to keep: that with most names already, then the oldest."""
    groups = _split([files], _device_and_size, skipped)
    groups = _split(groups, lambda p: _digest(p, _HEAD_BYTES), skipped)     # most differ at once
    groups = _split(groups, _digest, skipped)
    return [sorted(g, key=lambda p: (-p.stat().st_nlink, p.stat().st_mtime_ns, str(p))) for g in groups]


def _link(keep: Path, path: Path) -> None:
    """``path`` becomes another name of ``keep``, atomically."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        os.link(keep, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _quiet(path: Path, limit: float) -> bool:
    try:
        return path.is_file() and not path.is_symlink() and path.stat().st_mtime <= limit
    except OSError:
        return False


def compact(logs: Path | str = "logs", *, min_age_s: float = MIN_AGE_S, dry_run: bool = False,
            now: float | None = None) -> CompactReport:
    """Pack the events (of finished runs) and share the repeated inspection files under ``logs`` that
    nobody has written for ``min_age_s``. A file that cannot be compacted stays as it is and is reported."""
    logs, report = Path(logs), CompactReport()
    limit = (time.time() if now is None else now) - min_age_s
    if not dry_run:
        for path in logs.rglob(".*.tmp"):           # what a killed pass left half-written
            if _TMP.match(path.name) and _quiet(path, limit):
                path.unlink(missing_ok=True)
    for path in sorted(logs.rglob("events_*.jsonl")):
        if not _quiet(path, limit) or not _finished(path):
            continue
        try:
            saved = _pack(path, dry_run)
        except (OSError, EOFError, zlib.error) as exc:
            report.skipped.append(f"{path}: {exc}")
            continue
        report.packed += 1
        report.packed_bytes += saved
    files = [p for p in sorted(logs.rglob("inspect_*/*.npz")) if _quiet(p, limit)]
    try:
        for keep, *copies in _repeated(files, report.skipped):
            for path in copies:
                if keep.samefile(path):
                    continue
                size = path.stat().st_size
                # alone on its data? Otherwise another name of it keeps the space taken
                freed = size if path.stat().st_nlink == 1 else 0
                try:
                    if not filecmp.cmp(keep, path, shallow=False):
                        continue
                    if not dry_run:
                        _link(keep, path)
                except OSError as exc:              # e.g. a disk without hard links
                    report.skipped.append(f"{path}: {exc}")
                    continue
                report.linked += 1
                report.linked_bytes += freed
    except OSError as exc:                          # a file vanished while they were compared
        report.skipped.append(str(exc))
    return report


def compact_quietly(logs: Path | str = "logs") -> str | None:
    """:func:`compact` after a training: a line for the console if it freed anything. It never fails,
    not even with Ctrl+C: the run it follows has already finished well."""
    try:
        report = compact(logs)
    except (Exception, KeyboardInterrupt):  # noqa: BLE001
        return None
    return f"Logs        : {human(report.freed)} liberados al compactar runs anteriores" \
        if report.freed else None


def human(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def disk_usage(folder: Path | str) -> int:
    """Bytes the folder takes on disk, counting shared files once."""
    seen: dict[tuple[int, int], int] = {}
    for path in Path(folder).rglob("*"):
        if path.is_file() and not path.is_symlink():
            st = path.stat()
            seen[(st.st_dev, st.st_ino)] = st.st_blocks * 512
    return sum(seen.values())
