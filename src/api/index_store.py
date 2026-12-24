"""Index of what ``RunStore`` works out of each finished run, kept between starts of the web.

A finished run does not change, but reading its events and log again on every start takes seconds.
This is a **copy** that can be deleted at any time: ``logs/`` stays the only source. Each entry holds
the version of the files it came from (date and size) and the fingerprint of the code that computed
it, and one that does not match both is worked out again. Values are JSON, never ``pickle`` (reading
a tampered one would run code). Any failure of the index only makes the web slower: a damaged file is
deleted and made again, and one that is locked or cannot be written is ignored.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.analysis.inspection_cost import RunMeasure
from src.analysis.verdict import State, Verdict
from src.runs.run_summary import RunSummary

_REPO = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1              # of the table; what the entries say is covered by ``code_fingerprint``
_BUSY_S = 2.0

#: The code an entry depends on. ``test_index_store.py`` checks that nothing imported is missing.
CODE = ("src/runs/*.py", "src/views/*.py", "src/analysis/*.py", "src/data/cards.py", "src/data/bigearthnet_classes.py",
        "src/i18n.py", "src/run_manifest.py", "src/log_storage.py", "src/run_notes.py", "src/user_file.py", "src/api/service.py", "src/api/index_store.py")


def default_index_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "paravit" / "runs_index.sqlite3"


def code_files() -> list[Path]:
    return sorted({p for pattern in CODE for p in _REPO.glob(pattern)})


def code_fingerprint() -> str:
    """Hash of the code that computes the entries: a change in it makes the index start again, with
    no version number to remember to raise."""
    digest = hashlib.sha256()
    for path in code_files():
        digest.update(path.relative_to(_REPO).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


# ── values ─────────────────────────────────────────────────────────────────────

def _plain(value: Any) -> Any:
    """A NumPy scalar as a Python number; anything else is not for the index."""
    item = getattr(value, "item", None)
    if item is None:
        raise TypeError(f"not storable: {type(value).__name__}")
    return item()


def dump_summary(s: RunSummary) -> dict[str, Any]:
    out = asdict(s)
    out["verdict"]["state"] = s.verdict.state.value
    return out


def load_summary(d: dict[str, Any]) -> RunSummary:
    v = dict(d["verdict"])
    v["state"] = State(v["state"])
    v["problems"], v["levels"] = tuple(v["problems"]), tuple(v["levels"])
    return RunSummary(**{**d, "verdict": Verdict(**v), "curve": tuple(d["curve"])})


def dump_measure(m: RunMeasure | None) -> dict[str, Any] | None:
    return None if m is None else asdict(m)


def load_measure(d: dict[str, Any] | None) -> RunMeasure | None:
    return None if d is None else RunMeasure(**d)


# ── store ──────────────────────────────────────────────────────────────────────

class IndexStore:
    """Entries of one project root, by ``(kind, run)``. Thread-safe. Several roots, and several
    processes, can share the file."""

    MISSING = object()

    def __init__(self, root: Path, path: Path | None = None, code: str | None = None) -> None:
        self._root = str(Path(root).resolve())
        self._path = path if path is not None else default_index_path()
        self._code = code
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None
        self._entries: dict[tuple[str, str], tuple[str, str]] = {}
        self._opened = False

    def get(self, kind: str, run: str, version: str) -> Any:
        """The stored value (decoded JSON), or ``MISSING``."""
        with self._lock:
            self._open()
            found = self._entries.get((kind, run))
        if found is None or found[0] != version:
            return self.MISSING
        try:
            return json.loads(found[1])
        except ValueError:
            return self.MISSING

    def put(self, kind: str, run: str, version: str, value: Any) -> None:
        try:
            text = json.dumps(value, default=_plain)
        except (TypeError, ValueError):
            return
        with self._lock:
            self._open()
            self._entries[(kind, run)] = (version, text)
            self._write("INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?, ?)",
                        [(self._root, kind, run, version, self._code, text)])

    def keep_only(self, runs: Iterable[str]) -> None:
        """Forget the runs of this root that are no longer in ``logs/``, and what other code left."""
        with self._lock:
            self._open()
            self._write("DELETE FROM entries WHERE root = ? AND code <> ?", [(self._root, self._code)])
            gone = {run for _kind, run in self._entries} - set(runs)
            if gone:
                self._entries = {k: v for k, v in self._entries.items() if k[1] not in gone}
                self._write("DELETE FROM entries WHERE root = ? AND run = ?",
                            [(self._root, run) for run in gone])

    def close(self) -> None:
        with self._lock:
            self._drop_connection()

    # ── database (with the lock held) ──────────────────────────────────────────

    def _open(self) -> None:
        if self._opened:
            return
        self._opened = True
        for _attempt in range(2):
            try:
                self._code = self._code or code_fingerprint()
                self._connect()
                return
            except (OSError, sqlite3.OperationalError):     # locked, no permission, no space
                self._drop_connection()
                return
            except sqlite3.DatabaseError:                   # damaged, or not a database
                self._drop_connection()
                if not self._delete_file():
                    return

    def _connect(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = db = sqlite3.connect(self._path, timeout=_BUSY_S, check_same_thread=False)
        db.execute("PRAGMA journal_mode=WAL")       # a commit does not wait for the disk
        db.execute("PRAGMA synchronous=NORMAL")
        db.text_factory = lambda raw: raw.decode("utf-8", "replace")    # a broken text is one bad entry
        if not self._ready(db):
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not self._ready(db):             # another process may have made it meanwhile
                    db.execute("DROP TABLE IF EXISTS entries")
                    db.execute("CREATE TABLE entries (root TEXT, kind TEXT, run TEXT, version TEXT, code TEXT, "
                               "value TEXT, PRIMARY KEY (root, kind, run)) WITHOUT ROWID")
                    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._entries = {(kind, run): (version, value) for kind, run, version, value in db.execute(
            "SELECT kind, run, version, value FROM entries WHERE root = ? AND code = ?",
            (self._root, self._code))}

    @staticmethod
    def _ready(db: sqlite3.Connection) -> bool:
        return db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    def _write(self, sql: str, rows: list[tuple]) -> None:
        if self._db is None:
            return
        try:
            with self._db:
                self._db.executemany(sql, rows)
        except sqlite3.DatabaseError:
            # Busy, full or damaged: no more writes until the next start, so that a lock is waited for
            # only once. What was not stored is worked out again then.
            self._drop_connection()

    def _drop_connection(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error:
                pass
            self._db = None

    def _delete_file(self) -> bool:
        try:
            for suffix in ("", "-wal", "-shm"):
                Path(f"{self._path}{suffix}").unlink(missing_ok=True)
        except OSError:
            return False
        return True
