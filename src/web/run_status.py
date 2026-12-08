"""Derived state of a run for the tables and headers of the web (pure, no Streamlit).

The states are those of ``events_reader`` (running, completed, ...). A run with an
``events_*.jsonl`` takes it from the stream (``run_end`` status, else recency of the writes).
A run that only has a log has no explicit end marker: it counts as running while the log is
still being written and as completed afterwards, so a failed run of that kind cannot be told.
"""
from __future__ import annotations

import time

from src.web.events_reader import (
    COMPLETED, DEFAULT_STALLED_AFTER_S, EARLY_STOPPED, FINAL_STATES, INTERRUPTED, RUNNING,
    STALLED, _TAIL_BYTES, parse_event,
)


def _run_end_status(path) -> str | None:
    """Status of the ``run_end`` event at the end of an events file, None if there is none."""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            f.seek(max(size - _TAIL_BYTES, 0))
            tail = f.read()
    except OSError:
        return None
    for line in reversed(tail.splitlines()):
        if b'"run_end"' not in line:
            continue
        ev = parse_event(line)
        if ev is not None and ev["type"] == "run_end":
            status = ev.get("status")
            return status if status in FINAL_STATES else COMPLETED
    return None


def run_state(run, now: float | None = None,
              stalled_after_s: float = DEFAULT_STALLED_AFTER_S) -> str:
    """State key of ``run`` (see ``theme.STATUS``)."""
    now = time.time() if now is None else now
    events = getattr(run, "events_path", None)
    path = events if events is not None else run.log_path
    if events is not None:
        ended = _run_end_status(events)
        if ended:
            return ended
    try:
        age = now - path.stat().st_mtime
    except OSError:
        return "unknown"
    if age <= stalled_after_s:
        return RUNNING
    return STALLED if events is not None else COMPLETED


def finished_log_state(status: str, *, log_only: bool, finished_marker: bool) -> str:
    """A log-only run whose log already says ``Entrenamiento completado`` has ended, however
    recent its file is: a fresh clone or copy gives every log a new modification time, which
    alone would make all those runs look running for ``DEFAULT_STALLED_AFTER_S``."""
    if status == RUNNING and log_only and finished_marker:
        return COMPLETED
    return status


def settle_state(status: str, epochs_done: int, planned: int | None,
                 early_marker: bool = False, *, log_only: bool = False,
                 finished_marker: bool = False) -> str:
    """Final state of a run once its epochs are known.

    One with ``run_end`` may say ``early_stopped`` although it ran every planned epoch (the
    patience ran out on the last one): early stopped means fewer epochs than planned.

    A run with only a log (``log_only``) has no end marker, so ``run_state`` says ``completed``;
    its lines decide. ``[Early stopping]`` with epochs missing (or no plan) is early stopped;
    epochs missing with neither that line nor ``Entrenamiento completado`` is interrupted."""
    if status not in (COMPLETED, EARLY_STOPPED):
        return status
    if log_only:
        short = bool(planned) and epochs_done < planned
        if early_marker:
            return EARLY_STOPPED if short or not planned else COMPLETED
        return INTERRUPTED if short and not finished_marker else COMPLETED
    if planned:
        return EARLY_STOPPED if epochs_done < planned else COMPLETED
    return EARLY_STOPPED if early_marker or status == EARLY_STOPPED else COMPLETED
