"""Notas y etiquetas que el usuario pone a sus runs (sin torch ni FastAPI).

Todas van en un solo fichero, ``logs/run_notes.json``, con la ruta del log de cada run como clave. Es
un dato que no se puede recalcular, así que se trata como tal (:mod:`src.user_file`): escritura atómica,
candado entre procesos, copia ``run_notes.json.bak`` y un fichero que no se entiende, o que falta
habiendo copia, no se pisa nunca (:class:`NotesUnreadable`).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath

from src.user_file import BACKUP_SUFFIX, Unreadable, UserFile

FILE_NAME = "run_notes.json"
BACKUP_NAME = FILE_NAME + BACKUP_SUFFIX
MAX_TEXT = 2000
MAX_TAGS = 8
MAX_TAG = 30


class NotesUnreadable(Unreadable):
    """The notes cannot be read (see :class:`~src.user_file.Unreadable`)."""


class NoteChanged(Exception):
    """The note is no longer the one the caller had read."""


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


class NotesFile(UserFile):
    """The notes of a ``logs/`` folder."""

    FILE_NAME = FILE_NAME
    KEY = "runs"
    ERROR = NotesUnreadable

    def _empty(self) -> dict[str, dict]:
        return {}

    def _valid(self, content: object) -> bool:
        return isinstance(content, dict) and all(isinstance(v, dict) for v in content.values())

    def get(self, key: str) -> RunNote:
        """The note of a run; an empty one if it has none or the file cannot be read."""
        with self._lock:
            try:
                notes = self._load()
            except NotesUnreadable:
                return RunNote()
            return self._read(notes.get(self._key_of(notes, key), {}))

    def _key_of(self, notes: dict[str, dict], key: str) -> str:
        """Where the note of ``key`` is: under its own path, or under the one the log had before it was
        moved (same name, only one such note, and no log there any more)."""
        if key in notes:
            return key
        name = PurePosixPath(key).name
        moved = [k for k in notes if PurePosixPath(k).name == name and not (self.path.parent.parent / k).exists()]
        return moved[0] if len(moved) == 1 else key

    @staticmethod
    def _read(found: dict) -> RunNote:
        text, tags = found.get("text"), found.get("tags")
        return RunNote(text if isinstance(text, str) else "",
                       tuple(t for t in tags if isinstance(t, str)) if isinstance(tags, list) else ())

    def put(self, key: str, note: RunNote, seen: RunNote | None = None) -> None:
        """Store the note of a run; an empty one removes it. ``seen`` is the note the change was made
        on. Raises :class:`NotesUnreadable`, :class:`NoteChanged` (it is no longer ``seen``) and
        ``OSError`` without having touched the file."""
        with self._exclusive():
            notes = dict(self._load())
            old = self._key_of(notes, key)
            stored = self._read(notes.get(old, {}))
            if seen is not None and stored not in (seen, note):
                raise NoteChanged(key)
            notes.pop(old, None)
            if note:
                notes[key] = {"text": note.text, "tags": list(note.tags),
                              "updated": datetime.now().isoformat(timespec="seconds")}
            self._save(dict(sorted(notes.items())))
