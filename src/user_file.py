"""Un fichero JSON con datos propios del usuario, que no se pueden recalcular (sin torch ni FastAPI).

Lo comparten las notas (:mod:`src.run_notes`) y las comparaciones guardadas
(:mod:`src.saved_comparisons`): se escribe con un temporal y ``os.replace``, con un candado que también
vale entre procesos; la versión anterior queda en ``<nombre>.bak``, y un fichero que no se entiende, o
que falta habiendo copia, no se pisa nunca (:class:`Unreadable`).
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

BACKUP_SUFFIX = ".bak"
VERSION = 1


class Unreadable(Exception):
    """The file is damaged or not one of ours, or it is gone (``missing``) and its backup is still
    there: it is left for the user to look at."""

    def __init__(self, message: str, missing: bool = False) -> None:
        super().__init__(message)
        self.missing = missing


class UserFile:
    """``{"version": 1, KEY: ...}`` in a ``logs/`` folder, read again only when the file changes. A
    subclass gives the file its name, its key and what it takes as content."""

    FILE_NAME: str
    KEY: str
    ERROR: type[Unreadable] = Unreadable

    def __init__(self, logs: Path) -> None:
        self.path = Path(logs) / self.FILE_NAME
        self._backup = self.path.with_name(self.FILE_NAME + BACKUP_SUFFIX)
        self._lock = threading.Lock()
        self._version: tuple[int, int, int] | None = None
        self._content: Any = self._empty()

    def _empty(self) -> Any:
        raise NotImplementedError

    def _valid(self, content: Any) -> bool:
        raise NotImplementedError

    def _load(self) -> Any:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            if self._backup.exists():
                raise self.ERROR(f"{self.FILE_NAME} is missing", missing=True) from None
            self._version, self._content = None, self._empty()
            return self._content
        except OSError as exc:
            raise self.ERROR(str(exc)) from exc
        version = (st.st_mtime_ns, st.st_size, st.st_ino)
        if version != self._version:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                content = data[self.KEY]
                if data["version"] != VERSION or not self._valid(content):
                    raise ValueError("unknown format")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise self.ERROR(str(exc)) from exc
            self._version, self._content = version, content
        return self._content

    def problem(self) -> Unreadable | None:
        """Why the file cannot be read, so that its absence is not taken for having nothing."""
        with self._lock:
            try:
                self._load()
            except Unreadable as exc:
                return exc
        return None

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Against the other threads and, where the platform can, the other processes: the lock is on
        the folder itself, so it leaves no file behind."""
        with self._lock:
            try:
                import fcntl
            except ImportError:             # Windows
                yield
                return
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                os.close(fd)                # releases the lock

    def _save(self, content: Any) -> None:
        """Replace the content, keeping the version before. To be called inside ``_exclusive``."""
        text = json.dumps({"version": VERSION, self.KEY: content}, ensure_ascii=False, indent=1) + "\n"
        self._write(self._backup, self.path.read_bytes() if self.path.exists() else None)
        self._write(self.path, text.encode("utf-8"))
        self._version = None

    @staticmethod
    def _write(path: Path, content: bytes | None) -> None:
        if content is None:
            return
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            with tmp.open("wb") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
