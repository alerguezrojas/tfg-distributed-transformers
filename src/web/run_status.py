"""Derived state of a run for the tables and headers of the web (pure, no Streamlit).

The states are those of ``events_reader`` (running, completed, ...). A run with an
``events_*.jsonl`` takes it from the stream (``run_end`` status, else recency of the writes).
A run that only has a log has no explicit end marker: it counts as running while the log is
still being written and as completed afterwards, so a failed run of that kind cannot be told.
"""
from __future__ import annotations

import time

from src.web.events_reader import (
    COMPLETED, DEFAULT_STALLED_AFTER_S, EARLY_STOPPED, FINAL_STATES, RUNNING, STALLED,
    _TAIL_BYTES, parse_event,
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


def settle_state(status: str, epochs_done: int, planned: int | None,
                 early_marker: bool = False) -> str:
    """Final state of a run once its epochs are known.

    A run without events has no end marker (``run_state`` says ``completed``) and one with
    ``run_end`` may say ``early_stopped`` although it ran every planned epoch (the patience
    ran out on the last one). Early stopped means fewer epochs than planned (or, with no plan
    to compare, the ``[Early stopping]`` line of the log)."""
    if status not in (COMPLETED, EARLY_STOPPED):
        return status
    if planned:
        return EARLY_STOPPED if epochs_done < planned else COMPLETED
    return EARLY_STOPPED if early_marker or status == EARLY_STOPPED else COMPLETED
