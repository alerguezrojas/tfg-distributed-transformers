"""Las comparaciones que el usuario guarda con un nombre (sin torch ni FastAPI).

Van en ``logs/comparisons.json``. Cada una es la cadena de consulta de la página Comparar, no una
dirección: solo los parámetros que ``parseCompare`` conoce (``frontend/src/lib/compare.ts``). Son datos
que no se pueden recalcular y se tratan como las notas (:mod:`src.user_file`).
"""
from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from urllib.parse import parse_qsl

from src.user_file import Unreadable, UserFile

FILE_NAME = "comparisons.json"
MAX_ITEMS = 200
MAX_NAME = 80
MAX_SEARCH = 2000
PARAMS = frozenset({"dataset", "runs", "ref", "agg", "base"})
# What encodeURIComponent writes, plus the separators: no "/", ":", "?" or "#", so never a URL.
_QUERY = re.compile(r"[A-Za-z0-9_.!~*'()%,&=-]+")


class ComparisonsUnreadable(Unreadable):
    """The saved comparisons cannot be read."""


class ComparisonChanged(Exception):
    """The comparison no longer has the name the caller had read."""


class TooManyComparisons(Exception):
    """There are already ``MAX_ITEMS``."""


@dataclass(frozen=True)
class SavedComparison:
    id: str
    name: str
    search: str
    created: str


def clean_name(name: str) -> str:
    """On one line, without control characters or repeated spaces, and with something to see (letters,
    numbers, punctuation or symbols). Format characters stay: composed emoji need them. Raises
    ``ValueError``."""
    name = " ".join(name.split())
    name = " ".join("".join(c for c in name if unicodedata.category(c) != "Cc").split())
    if len(name) > MAX_NAME or not any(unicodedata.category(c)[0] in "LNPS" for c in name):
        raise ValueError(f"a name of 1 to {MAX_NAME} characters")
    return name


def clean_search(search: str) -> str:
    """The query string of Compare, with its ``?``. Raises ``ValueError``."""
    query = search.removeprefix("?")
    if len(query) > MAX_SEARCH or not _QUERY.fullmatch(query):
        raise ValueError("not a query string of Compare")
    pairs = parse_qsl(query, keep_blank_values=True, strict_parsing=True)
    params = dict(pairs)
    if len(params) != len(pairs) or not PARAMS.issuperset(params) or not params.get("runs", "").strip(", "):
        raise ValueError("not a query string of Compare")
    return f"?{query}"


class ComparisonsFile(UserFile):
    """The saved comparisons of a ``logs/`` folder, in the order they were saved."""

    FILE_NAME = FILE_NAME
    KEY = "comparisons"
    ERROR = ComparisonsUnreadable

    def _empty(self) -> list[dict]:
        return []

    def _valid(self, content: object) -> bool:
        return isinstance(content, list) and all(
            isinstance(c, dict) and all(isinstance(c.get(k), str) for k in ("id", "name", "search", "created"))
            for c in content)

    def all(self) -> list[SavedComparison]:
        """Raises :class:`ComparisonsUnreadable`."""
        with self._lock:
            return [SavedComparison(c["id"], c["name"], c["search"], c["created"]) for c in self._load()]

    def add(self, name: str, search: str) -> SavedComparison:
        """Raises ``ValueError``, :class:`ComparisonsUnreadable`, :class:`TooManyComparisons` and
        ``OSError`` without having touched the file."""
        saved = SavedComparison(uuid.uuid4().hex, clean_name(name), clean_search(search),
                                datetime.now().isoformat(timespec="seconds"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._exclusive():
            items = self._load()
            if len(items) >= MAX_ITEMS:
                raise TooManyComparisons(MAX_ITEMS)
            self._save([*items, asdict(saved)])
        return saved

    def rename(self, comparison_id: str, name: str, seen: str | None = None) -> SavedComparison:
        """``seen`` is the name the change was made on. Raises what :meth:`add` does, ``KeyError``
        (no such comparison) and :class:`ComparisonChanged`."""
        name = clean_name(name)
        self._require_folder(comparison_id)
        with self._exclusive():
            items, at = self._find(comparison_id)
            if seen is not None and items[at]["name"] not in (seen, name):
                raise ComparisonChanged(comparison_id)
            items[at] = {**items[at], "name": name}
            self._save(items)
        return SavedComparison(comparison_id, name, items[at]["search"], items[at]["created"])

    def remove(self, comparison_id: str, seen: str | None = None) -> None:
        """``seen`` is the name of the one that was asked to be deleted. Raises ``KeyError``,
        :class:`ComparisonChanged`, :class:`ComparisonsUnreadable` and ``OSError``."""
        self._require_folder(comparison_id)
        with self._exclusive():
            items, at = self._find(comparison_id)
            if seen is not None and items[at]["name"] != seen:
                raise ComparisonChanged(comparison_id)
            del items[at]
            self._save(items)

    def _require_folder(self, comparison_id: str) -> None:
        """The lock is on the folder: without it there is nothing to change."""
        if not self.path.parent.exists():
            raise KeyError(comparison_id)

    def _find(self, comparison_id: str) -> tuple[list[dict], int]:
        items = list(self._load())
        for at, item in enumerate(items):
            if item["id"] == comparison_id:
                return items, at
        raise KeyError(comparison_id)
