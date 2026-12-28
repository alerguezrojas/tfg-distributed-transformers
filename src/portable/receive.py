"""Brings to this clone what another one shares (``share.py``): only what is missing, and checked.

Nothing that comes from the other side decides where it is written: each name goes through ``bundle.place``.
A file only takes its name when it is whole and its SHA-256 is right, so a cut leaves nothing half done and
repeating it goes on. A file of a run that is already here with another content stays as it is and is said.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import threading
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Protocol

from src.portable import PHOTOS, PROFILE, bundle, frontend, samples
from src.portable.share import CHANGED, LIST, PORT, Entry, digest

WORKERS = 4
_BLOCK = 2**20
_TIMEOUT_S = 30
_MAX_LIST_BYTES = 32 * 2**20


class CannotReceive(RuntimeError):
    """The message says what to look at."""


class Changed(CannotReceive):
    """That file is no longer the one of the list: the others can still come."""


class Source(Protocol):
    def entries(self) -> list[Entry]: ...

    def open(self, position: int) -> "contextmanager[BinaryIO]": ...


def _parsed(raw: bytes) -> list[Entry]:
    try:
        return [Entry(str(e["name"]), int(e["size"]), str(e["sha256"]), int(e["mtime"])) for e in json.loads(raw)]
    except (ValueError, KeyError, TypeError) as err:
        raise CannotReceive("the list of files is not valid: are both clones on the same version?") from err


class Network:
    """A ``paravit share`` of the local network. Each thread keeps its connection."""

    def __init__(self, address: str, code: str) -> None:
        host, _, port = address.partition(":")
        if not host or (port and not port.isdigit()):
            raise CannotReceive(f"not an address: {address}")
        self._host, self._port = host, int(port or PORT)
        self._headers = {"Authorization": f"Bearer {code.strip().upper()}"}
        self._local = threading.local()

    def _ask(self, path: str) -> http.client.HTTPResponse:
        for attempt in (1, 2):                           # a connection kept open may have been closed meanwhile
            connection = getattr(self._local, "connection", None)
            if connection is None:
                connection = self._local.connection = http.client.HTTPConnection(self._host, self._port, timeout=_TIMEOUT_S)
            try:
                connection.request("GET", path, headers=self._headers)
                answer = connection.getresponse()
                break
            except (OSError, http.client.HTTPException) as err:
                self._drop()
                if attempt == 2:
                    raise CannotReceive(f"{self._host}:{self._port} does not answer ({err}). Is `paravit share` still open there, "
                                        "and are both machines on the same network?") from err
        if answer.status == 403:
            raise CannotReceive("the code is not right (or there were too many wrong ones: open `paravit share` again)")
        if answer.status == CHANGED:
            answer.read()
            raise Changed(path)
        if answer.status != 200:
            raise CannotReceive(f"the other machine answered {answer.status} for {path}")
        return answer

    def _drop(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
            self._local.connection = None

    def entries(self) -> list[Entry]:
        return _parsed(self._ask(f"/{LIST}").read(_MAX_LIST_BYTES))

    @contextmanager
    def open(self, position: int) -> Iterator[BinaryIO]:
        answer = self._ask(f"/{position}")
        try:
            yield answer
        finally:
            if not answer.isclosed():                    # not read to the end: the connection is no longer usable
                self._drop()


class Zip:
    """The file of ``paravit share --zip``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def entries(self) -> list[Entry]:
        try:
            with zipfile.ZipFile(self._path) as z:
                return _parsed(z.read(LIST))
        except (OSError, KeyError, zipfile.BadZipFile) as err:
            raise CannotReceive(f"{self._path} is not a file of `paravit share --zip` ({err})") from err

    @contextmanager
    def open(self, position: int) -> Iterator[BinaryIO]:
        with zipfile.ZipFile(self._path) as z, z.open(str(position)) as f:
            yield f


@dataclass
class Result:
    new: int = 0
    same: int = 0
    kept: list[str] = field(default_factory=list)        # of a run, here with another content
    refused: list[str] = field(default_factory=list)     # may not go anywhere
    changed: list[str] = field(default_factory=list)     # there, since ``share`` was opened


def _is_same(path: Path, entry: Entry) -> bool:
    return path.is_file() and path.stat().st_size == entry.size and digest(path) == entry.sha256


def _write(source: Source, position: int, entry: Entry, target: Path, step: Callable[[int], None]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part, found, size = target.with_name(f".{target.name}.part"), hashlib.sha256(), 0
    try:
        with source.open(position) as src, open(part, "wb") as dst:
            while size <= entry.size and (block := src.read(_BLOCK)):
                found.update(block)
                dst.write(block)
                size += len(block)
                step(len(block))
        if size == entry.size and found.hexdigest() != entry.sha256:
            raise Changed(entry.name)
        if size != entry.size:
            raise CannotReceive(f"{entry.name} did not arrive whole. Run it again: it goes on from here")
        os.utime(part, (entry.mtime, entry.mtime))
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def _write_or_name(source: Source, position: int, entry: Entry, target: Path, step: Callable[[int], None]) -> str:
    """The name of the file if it has changed there since the list was made; empty if it is written."""
    try:
        _write(source, position, entry, target, step)
    except Changed:
        return entry.name
    return ""


def _fits(entries: list[Entry], root: Path) -> bool:
    """Is the built frontend that comes the one of the version of this clone, and is it missing here?"""
    mine = hashlib.sha256(frontend.version(root).encode("utf-8")).hexdigest()
    return not frontend.is_current(root) and any(e.name == f"{bundle.DIST}/version.txt" and e.sha256 == mine for e in entries)


def _missing(entries: list[Entry], places: list[Path | None], same: list[bool], new_web: bool,
             result: Result) -> list[tuple[int, Entry, Path]]:
    """What has to be brought; ``result`` notes why the others do not."""
    todo = []
    for i, (entry, target) in enumerate(zip(entries, places)):
        if target is None:
            result.refused.append(entry.name)
        elif same[i]:
            result.same += 1
        elif target.exists() and bundle.is_result(entry.name):
            result.kept.append(entry.name)
        elif new_web or not entry.name.startswith(f"{bundle.DIST}/"):
            todo.append((i, entry, target))
    return todo


def receive(source: Source, root: Path, start: Callable[[int, int], None] = lambda files, size: None,
            step: Callable[[int], None] = lambda size: None) -> Result:
    """Bring what is missing. ``start`` is told how many files and bytes there are to bring; ``step``, what arrives."""
    result, entries = Result(), source.entries()
    with ThreadPoolExecutor(WORKERS) as pool:
        places = [bundle.place(root, e.name) for e in entries]
        same = list(pool.map(lambda pair: pair[0] is not None and _is_same(*pair), zip(places, entries)))
        todo = _missing(entries, places, same, _fits(entries, root), result)
        size = sum(e.size for _, e, _ in todo)
        free = shutil.disk_usage(root).free
        if size > free:
            raise CannotReceive(f"there is not enough space: {size / 1e9:.1f} GB are needed and there are {free / 1e9:.1f}")
        start(len(todo), size)
        # The log of a run goes last: the web finds a run by it, and must not find one with half its files.
        for logs in (False, True):
            batch = [t for t in todo if (t[2].suffix == ".log") is logs]
            for name in pool.map(lambda t: _write_or_name(source, *t, step), batch):
                if name:
                    result.changed.append(name)
                else:
                    result.new += 1
    apart = {*result.kept, *result.changed}
    bundle.ignore(root, (e.name for e in entries if bundle.is_result(e.name) and e.name not in apart))
    photos = [e.name.removeprefix(f"{PHOTOS}/") for e, p in zip(entries, places) if p and e.name.startswith(f"{PHOTOS}/")]
    if photos:
        profile = root / "configs" / "machines" / f"{PROFILE}.yaml"
        profile.write_text(samples.profile(photos, (root / PHOTOS).resolve()), encoding="utf-8")
    return result
