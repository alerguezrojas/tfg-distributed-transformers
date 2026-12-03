"""Cached summaries of the runs for the Runs and Run pages.

A summary reads the events stream, the epoch table and the test CSVs of a run, so it is cached
per run and per the modification times of those files: 180 runs cost one pass the first time and
nothing while the logs do not change. A run that was written to recently also takes a time
bucket in its key, so a run that stops being written is seen as stalled without a new write.
"""
from __future__ import annotations

import time

import streamlit as st

from src.web.run_summary import RunSummary, fold_events, held_out_metric, summarize
from src.web.ui.helpers import _load_df, _load_test_aggregate

_RECENT_S = 24 * 3600          # a run written to in the last day can still change state
_BUCKET_S = 30                 # resolution of the "no writes for a while" check


def _mtime(path) -> float:
    try:
        return path.stat().st_mtime if path is not None else 0.0
    except OSError:
        return 0.0


def _stamp(run, now: float) -> tuple:
    """Everything whose change makes a summary stale: file mtimes and, for a run written to
    recently, the clock."""
    paths = [run.events_path, run.log_path, run.epoch_csv_path, *run.test_csv_paths]
    times = tuple(_mtime(p) for p in paths)
    recent = now - max(times) < _RECENT_S
    return (*times, int(now // _BUCKET_S) if recent else 0)


@st.cache_data(show_spinner=False, max_entries=1024)
def _summary(_run, stamp: tuple, key: str) -> RunSummary:
    df = _load_df(str(_run.log_path), str(_run.epoch_csv_path) if _run.epoch_csv_path else None)
    state = fold_events(_run.events_path) if _run.events_path else None
    test = held_out_metric(_run, lambda p: _load_test_aggregate(str(p)))
    return summarize(_run, df, state, test)


def run_summary(run) -> RunSummary:
    """Summary of one run, cached by (path, mtimes)."""
    return _summary(run, _stamp(run, time.time()), str(run.log_path))


def run_summaries(runs) -> dict[str, RunSummary]:
    """``{timestamp: summary}`` of every run."""
    return {r.timestamp: run_summary(r) for r in runs}
