"""Live stream of a run: its events and its log as Server-Sent Events (docs/web_v2.md, "Consola").

Read-only and without torch. The stream follows two files by byte offset, the run's
``events_*.jsonl`` and its ``train_*.log``, and sends what was appended since the last read:

- ``update``: ``{"events": [...], "log": [{"n", "text", "anomaly"}, ...]}``, with ``"reset": true``
  if the events file was replaced (the client starts its events over). The heavy inspection
  events (layers, histograms, xray...) go without their payload: the console only places them on
  the timeline, and their pages read them in full.
- ``end``: ``{"status"}``, once the run has ended (``run_end`` or nothing written for
  ``DEFAULT_STALLED_AFTER_S``) and everything written was sent. Without ``run_end`` the status is
  the Run page's when it is a final one (a run that only has a log), else ``stalled`` or
  ``unknown``. The client closes then.
- A comment (``: ping``) every ``PING_S`` with nothing new, so that proxies and the browser keep
  the connection and the server notices a closed tab.

Each ``update`` carries ``id: <events offset>.<log offset>.<log line>``: the browser sends it back
in ``Last-Event-ID`` when it reconnects, and the stream resumes there without repeating or losing
anything. A first connection sends the whole events file (without payloads) and the last
``LOG_TAIL_BYTES`` of the log. Only complete lines are sent: a half-written one waits for the next
read. The paths come from the discovered run, never from the request.

A run older than the events file may have its per-batch values in ``batch_metrics_*.csv``: a first
connection sends them as ``batch`` events, so its charts are drawn like the others'.
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool

from src.log_storage import content_size, open_events, stored
from src.runs.events_reader import DEFAULT_STALLED_AFTER_S, FINAL_STATES, parse_event
from src.runs.log_anomalies import is_anomaly

POLL_S = 1.0                 # how often the files are looked at
PING_S = 15.0                # a comment after this long without an update
MAX_STREAM_S = 1800.0        # then the server closes and the browser reconnects with its id
CHUNK_BYTES = 1 << 20        # at most this much of each file per read (a backlog goes in steps)
LOG_TAIL_BYTES = 64 << 10    # what a first connection gets of the log
MAX_LINE_CHARS = 4000        # as the Log tab: a progress bar rewriting itself makes one huge line
RETRY_MS = 3000              # the browser's wait before reconnecting

# Events sent whole; any other type goes as {"v", "type", "time", "epoch"} (and "kind"/"level").
FULL_TYPES = frozenset({"epoch_start", "batch", "epoch_end", "early_stop", "heartbeat",
                        "system", "alert", "run_end"})
_RUN_START_KEYS = ("run_id", "dataset", "task", "model", "mode", "world_size", "epochs",
                   "select_metric", "job_id")
_SLIM_KEYS = ("v", "type", "time", "epoch", "kind", "level")
_CURSOR = re.compile(r"\d{1,15}\.\d{1,15}\.\d{1,15}", re.ASCII)


@dataclass(frozen=True)
class Cursor:
    """Where the stream is: byte offsets of the two files and the number of the next log line."""

    events: int = 0
    log: int = 0
    line: int = 1

    def __str__(self) -> str:
        return f"{self.events}.{self.log}.{self.line}"

    @classmethod
    def parse(cls, text: str | None) -> Cursor | None:
        """The cursor of an id sent by the stream, or None if it is not one."""
        if not text:
            return None
        if not _CURSOR.fullmatch(text.strip()):
            return None
        events, log, line = (int(p) for p in text.strip().split("."))
        return cls(events, log, max(line, 1))


def read_lines(path: Path | None, offset: int,
               limit: int | None = None) -> tuple[list[bytes], int, bool]:
    """The complete lines appended to ``path`` after ``offset`` (at most ``limit`` bytes), the
    offset after the last one and whether the file was read again from the start (it is shorter
    than ``offset``: replaced). The first ``limit`` bytes of a longer line are dropped, so it cannot
    stop the stream; its rest arrives as a line of its own."""
    if path is None:
        return [], offset, False
    limit = limit or CHUNK_BYTES
    restarted = False
    try:
        size = content_size(path)
        if size < offset:
            offset, restarted = 0, True
        if size == offset:
            return [], offset, restarted
        with open_events(path) as f:
            f.seek(offset)
            chunk = f.read(limit)
    except OSError:
        return [], offset, restarted
    end = chunk.rfind(b"\n")
    if end == -1:
        return [], offset + (len(chunk) if len(chunk) >= limit else 0), restarted
    return chunk[:end].split(b"\n"), offset + end + 1, restarted


def tail_start(path: Path | None, keep: int = LOG_TAIL_BYTES) -> tuple[int, int]:
    """Where a first connection starts reading the log: the first line inside its last ``keep``
    bytes, and that line's number (the lines before it are counted, not kept)."""
    if path is None:
        return 0, 1
    try:
        size = path.stat().st_size
        start = max(0, size - keep)
        line = 1
        with path.open("rb") as f:
            while f.tell() < start:
                block = f.read(min(1 << 20, start - f.tell()))
                if not block:
                    break
                line += block.count(b"\n")
            if start:
                rest = f.readline()             # finish the line cut by ``start``
                if rest.endswith(b"\n"):
                    line += 1
                start += len(rest)
    except OSError:
        return 0, 1
    return start, line


def slim_event(ev: dict[str, Any]) -> dict[str, Any]:
    """The event as the console needs it: whole for the training loop, the run header for
    ``run_start`` (without the config) and only where and when for the inspection events."""
    kind = ev["type"]
    if kind in FULL_TYPES:
        return ev
    if kind == "run_start":
        out = {k: ev[k] for k in ("v", "type", "time", *_RUN_START_KEYS) if k in ev}
        env = ev.get("env")
        if isinstance(env, dict) and isinstance(env.get("devices"), list):
            out["devices"] = [str(d) for d in env["devices"]][:16]
        return out
    return {k: ev[k] for k in _SLIM_KEYS if k in ev}


def sent_run_end(path: Path | None, offset: int, window: int = 64 << 10) -> dict | None:
    """The ``run_end`` among the events before ``offset`` (already sent before a reconnection),
    looked for in the last ``window`` bytes: it is the run's last event."""
    if path is None or offset <= 0:
        return None
    try:
        with open_events(path) as f:
            start = max(0, offset - window)
            f.seek(start)
            chunk = f.read(offset - start)
    except OSError:
        return None
    for raw in reversed(chunk.split(b"\n")):
        if b"run_end" in raw:
            ev = parse_event(raw)
            if ev is not None and ev["type"] == "run_end":
                return ev
    return None


def log_entries(lines: list[bytes], first: int) -> list[dict[str, Any]]:
    entries = []
    for k, raw in enumerate(lines):
        text = raw.decode("utf-8", errors="replace").rstrip("\r")
        entries.append({"n": first + k, "text": text[:MAX_LINE_CHARS], "anomaly": is_anomaly(text)})
    return entries


def _final_status(events_path: Path | None, log_path: Path | None, run_end: dict | None,
                  known_status: str | None, now: float, stalled_after_s: float) -> str | None:
    """The run's final state, or None while it may still write. Without a ``run_end`` and with
    nothing written for ``stalled_after_s``: the state the Run page gives (``known_status``, from
    the log for a run without events) if it is a final one; else ``stalled`` for a run whose events
    stopped and ``unknown`` for a run that only has a log."""
    if run_end is not None:
        status = run_end.get("status")
        return status if status in FINAL_STATES else "completed"
    mtimes = []
    for path in (events_path, log_path):
        try:
            if path is not None:
                mtimes.append(stored(path).stat().st_mtime)
        except OSError:
            pass
    if mtimes and now - max(mtimes) <= stalled_after_s:
        return None
    if known_status in FINAL_STATES:
        return known_status
    has_events = events_path is not None and stored(events_path).is_file()
    return "stalled" if has_events else "unknown"


def _message(event: str, data: dict[str, Any], cursor: Cursor | None = None) -> str:
    head = f"id: {cursor}\n" if cursor is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data, separators=(',', ':'), allow_nan=False)}\n\n"


@dataclass
class _Tick:
    """What one read of the two files gave."""

    events: list[dict[str, Any]]
    log: list[dict[str, Any]]
    cursor: Cursor
    run_end: dict | None
    reset: bool          # the events file was replaced: the client starts over
    more: bool           # a complete line is still unread (a backlog): read on without waiting


def _read_tick(events_path: Path | None, log_path: Path | None, cursor: Cursor) -> _Tick:
    """One read of both files from ``cursor`` (blocking: the stream runs it in a thread)."""
    raw_events, ev_offset, ev_restarted = read_lines(events_path, cursor.events)
    raw_log, log_offset, log_restarted = read_lines(log_path, cursor.log)
    first_line = 1 if log_restarted else cursor.line
    events, run_end = [], None
    for raw in raw_events:
        ev = parse_event(raw)
        if ev is None:
            continue
        if ev["type"] == "run_end":
            run_end = ev
        events.append(slim_event(ev))
    entries = log_entries(raw_log, first_line)
    return _Tick(events, entries, Cursor(ev_offset, log_offset, first_line + len(raw_log)), run_end,
                 ev_restarted, _more_waiting(events_path, ev_offset, log_path, log_offset))


def _start(events_path: Path | None, log_path: Path | None,
           cursor: Cursor | None) -> tuple[Cursor, dict | None]:
    """Where the stream starts and the ``run_end`` already sent before it (blocking)."""
    if cursor is None:
        log_offset, line = tail_start(log_path)
        cursor = Cursor(0, log_offset, line)
    return cursor, sent_run_end(events_path, cursor.events)


def batch_events(csv_path: Path | None) -> list[dict[str, Any]]:
    """The rows of a ``batch_metrics_*.csv`` as ``batch`` events (older files lack some columns)."""
    if csv_path is None:
        return []
    events = []
    try:
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    v = {k: float(x) for k, x in row.items() if k and x}
                    where = {k: int(v.pop(k)) for k in ("epoch", "batch", "n_batches")}
                except (KeyError, TypeError, ValueError):
                    continue                        # a line cut short
                events.append({"v": 1, "type": "batch", **where,
                               "metrics": {k: x for k, x in v.items() if math.isfinite(x)}})
    except (OSError, UnicodeDecodeError):
        return []
    return events


async def stream(events_path: Path | None, log_path: Path | None, cursor: Cursor | None,
                 disconnected: Callable[[], Awaitable[bool]], *, known_status: str | None = None,
                 batch_csv: Path | None = None, poll_s: float = POLL_S, ping_s: float = PING_S, max_s: float = MAX_STREAM_S,
                 stalled_after_s: float = DEFAULT_STALLED_AFTER_S,
                 clock: Callable[[], float] = time.time) -> AsyncIterator[str]:
    """The SSE messages of one run from ``cursor`` (None: first connection) until it ends, the
    client goes away or ``max_s`` passes. ``known_status`` is the run's state as the Run page
    gives it, for the end of a run without ``run_end``; ``batch_csv``, its per-batch table, used only
    if it has no events. The file reads run in a worker thread, so
    a long backlog does not hold up the rest of the API."""
    old_batches = await run_in_threadpool(batch_events, batch_csv) \
        if events_path is None and cursor is None else []
    cursor, run_end = await run_in_threadpool(_start, events_path, log_path, cursor)
    yield f"retry: {RETRY_MS}\n\n"
    if old_batches:
        yield _message("update", {"events": old_batches, "log": []}, cursor)
    started = last_sent = clock()
    while True:
        tick = await run_in_threadpool(_read_tick, events_path, log_path, cursor)
        cursor = tick.cursor
        run_end = tick.run_end or (None if tick.reset else run_end)
        now = clock()
        if tick.events or tick.log or tick.reset:
            data: dict[str, Any] = {"events": tick.events, "log": tick.log}
            if tick.reset:
                data["reset"] = True
            yield _message("update", data, cursor)
            last_sent = now
        if tick.more and now - started <= max_s:
            continue                                    # a backlog: read on without waiting
        status = _final_status(events_path, log_path, run_end, known_status, now, stalled_after_s)
        if status is not None:
            yield _message("end", {"status": status})
            return
        if now - started > max_s or await disconnected():
            return
        if now - last_sent >= ping_s:
            yield ": ping\n\n"
            last_sent = now
        await asyncio.sleep(poll_s)


def _more_waiting(events_path: Path | None, ev_offset: int, log_path: Path | None,
                  log_offset: int) -> bool:
    """Whether a file still holds a complete line past its offset (a backlog bigger than one read)."""
    for path, offset in ((events_path, ev_offset), (log_path, log_offset)):
        try:
            if path is not None and content_size(path) - offset > 0:
                with open_events(path) as f:
                    f.seek(offset)
                    if b"\n" in f.read(CHUNK_BYTES):
                        return True
        except OSError:
            continue
    return False
