"""Notas y etiquetas que el usuario pone a sus runs (sin torch ni FastAPI).

Todas van en un solo fichero, ``logs/run_notes.json``, con la ruta del log de cada run como clave. Es
el único dato de la web que no se puede recalcular, así que se trata como tal: se escribe con un
temporal y ``os.replace``, la versión anterior queda en ``run_notes.json.bak`` y un fichero que no se
entiende no se pisa nunca (:class:`NotesUnreadable`).
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

FILE_NAME = "run_notes.json"
VERSION = 1
MAX_TEXT = 2000
MAX_TAGS = 8
MAX_TAG = 30


class NotesUnreadable(Exception):
    """The file exists and is not one of ours, or is damaged: it is left for the user to look at."""


@dataclass(frozen=True)
class RunNote:
    text: str = ""
    tags: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.text or self.tags)


def clean_tags(tags: Sequence[str]) -> tuple[str, ...]:
    """Without ``#``, commas or repeated spaces, and each one once, whatever its capitals."""
    seen: dict[str, str] = {}
    for tag in tags:
        name = " ".join(tag.replace(",", " ").split()).lstrip("#").strip()
        if name:
            seen.setdefault(name.casefold(), name)
    return tuple(seen.values())


def make_note(text: str, tags: Sequence[str]) -> RunNote:
    """A note within the limits. Raises ``ValueError``."""
    note = RunNote(text.strip(), clean_tags(tags))
    if len(note.text) > MAX_TEXT:
        raise ValueError(f"text over {MAX_TEXT} characters")
    if len(note.tags) > MAX_TAGS or any(len(t) > MAX_TAG for t in note.tags):
        raise ValueError(f"over {MAX_TAGS} tags, or a tag over {MAX_TAG} characters")
    return note


class NotesFile:
    """The notes of a ``logs/`` folder, read again only when the file changes."""

    def __init__(self, logs: Path) -> None:
        self.path = Path(logs) / FILE_NAME
        self._lock = threading.Lock()
        self._version: tuple[int, int] | None = None
        self._notes: dict[str, dict] = {}

    def _load(self) -> dict[str, dict]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self._version, self._notes = None, {}
            return self._notes
        except OSError as exc:
            raise NotesUnreadable(str(exc)) from exc
        version = (st.st_mtime_ns, st.st_size)
        if version != self._version:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                notes = data["runs"]
                if data["version"] != VERSION or not isinstance(notes, dict) \
                        or not all(isinstance(v, dict) for v in notes.values()):
                    raise ValueError("unknown format")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise NotesUnreadable(str(exc)) from exc
            self._version, self._notes = version, notes
        return self._notes

    def get(self, key: str) -> RunNote:
        """The note of a run; an empty one if it has none or the file cannot be read."""
        with self._lock:
            try:
                found = self._load().get(key, {})
            except NotesUnreadable:
                return RunNote()
        text, tags = found.get("text"), found.get("tags")
        return RunNote(text if isinstance(text, str) else "",
                       tuple(t for t in tags if isinstance(t, str)) if isinstance(tags, list) else ())

    def put(self, key: str, note: RunNote) -> None:
        """Store the note of a run; an empty one removes it. Raises :class:`NotesUnreadable` and
        ``OSError`` without having touched the file."""
        with self._lock:
            notes = dict(self._load())
            if note:
                notes[key] = {"text": note.text, "tags": list(note.tags),
                              "updated": datetime.now().isoformat(timespec="seconds")}
            else:
                notes.pop(key, None)
            text = json.dumps({"version": VERSION, "runs": dict(sorted(notes.items()))},
                              ensure_ascii=False, indent=1) + "\n"
            self._write(self.path.with_name(FILE_NAME + ".bak"),
                        self.path.read_bytes() if self.path.exists() else None)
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
