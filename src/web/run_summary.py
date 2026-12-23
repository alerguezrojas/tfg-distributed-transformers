"""One-line summary of a run for the Runs table and the head of the Run page (pure, no Streamlit).

Joins what the web knows about a run (the events stream when there is one, else its epoch table
from the CSV or the log, plus the held-out test CSVs) into a :class:`RunSummary`: state, verdict
(``src/analysis/verdict.py``), best validation metric, test metric, duration and energy. The
caller supplies the loaded pieces, so this module has no cache of its own; the web caches the
result per (file, mtime) in ``src/web/ui/run_data.py``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.analysis.verdict import RunSnapshot, State, Verdict, verdict
from src.web.events_reader import RUNNING, EventsFollower, RunState
from src.i18n import tr
from src.web.eval_parser import parse_eval_csv
from src.web.run_select import metric_from_aggregate
from src.web.run_status import finished_log_state, run_state, settle_state
from src.web.verdict_adapters import snapshot_from_frame, snapshot_from_state

_TRAIN_ENERGY_J, _EVAL_ENERGY_WH = "energy_train_j", "energy_eval_wh"


@dataclass(frozen=True)
class RunSummary:
    state: str                          # a key of ``theme.STATUS``
    verdict: Verdict
    metric_name: str
    best: float | None = None           # best validation value of the main metric
    best_epoch: int | None = None
    test: float | None = None           # held-out test value of the same metric
    duration_s: float | None = None     # see ``_duration`` for where it comes from
    energy_kwh: float | None = None
    epochs_done: int = 0
    planned_epochs: int | None = None
    curve: tuple[float, ...] = ()       # validation value of the main metric, epoch by epoch

    @property
    def running(self) -> bool:
        return self.state == RUNNING

    @property
    def progress(self) -> float | None:
        """Fraction of the planned epochs finished (0..1), None when the plan is unknown."""
        if not self.planned_epochs:
            return None
        return min(self.epochs_done / self.planned_epochs, 1.0)

    @property
    def eta(self) -> datetime | None:
        return self.verdict.eta if self.running else None


def fold_events(path: Path | str, max_bytes: int | None = None) -> RunState:
    """The whole events file folded into a state (one read; the Run page follows it instead).
    Over the size limit it is not read: ``state.too_large`` says why."""
    follower = EventsFollower(path, max_bytes)
    follower.poll()
    return follower.state


def held_out_metric(run, parse=parse_eval_csv, metric_key: str | None = None) -> float | None:
    """Best value of the run's main metric (or of ``metric_key``) over its held-out test CSVs
    (None without any)."""
    key = metric_key or run.main_metric.key
    values = []
    for path in getattr(run, "test_csv_paths", []):
        _per_class, aggregate = parse(path)
        value = metric_from_aggregate(key, aggregate)
        if value is not None:
            values.append(value)
    return max(values) if values else None


def energy_kwh(df: pd.DataFrame | None) -> float | None:
    """Energy of the run in kWh from the log's energy columns (``--fn energy``), else None."""
    if df is None or df.empty:
        return None
    wh, found = 0.0, False
    if _TRAIN_ENERGY_J in df.columns and df[_TRAIN_ENERGY_J].notna().any():
        wh += float(df[_TRAIN_ENERGY_J].sum()) / 3600.0
        found = True
    if _EVAL_ENERGY_WH in df.columns and df[_EVAL_ENERGY_WH].notna().any():
        wh += float(df[_EVAL_ENERGY_WH].sum())
        found = True
    return wh / 1000.0 if found else None


def _duration(snapshot: RunSnapshot) -> float | None:
    """Duration shown everywhere in the web (table, run header, verdict): the ``run_end``
    ``total_time_s`` when the run has events (wall clock of the whole run, evaluation included),
    else the sum of the epoch times of its table. The two differ by the time outside the epochs,
    so compare durations of runs of the same kind; the verdict uses the same rule."""
    if snapshot.total_time_s:
        return float(snapshot.total_time_s)
    times = [e.epoch_time_s for e in snapshot.epochs if e.epoch_time_s is not None]
    return float(sum(times)) if times else None


def snapshot(run, df: pd.DataFrame | None, state: RunState | None, status: str,
              now: float) -> RunSnapshot:
    if state is not None and (state.run_start or state.epoch_ends):
        return snapshot_from_state(state)
    mtime = _mtime(run)
    return snapshot_from_frame(df, getattr(run, "meta", None), metric=run.main_metric,
                               ended=status != RUNNING,
                               last_event_time=mtime if mtime is not None else now)


def _mtime(run) -> float | None:
    try:
        return run.log_path.stat().st_mtime
    except OSError:
        return None


def _too_large_summary(run, note: str) -> RunSummary:
    """Summary of a run whose events or log are over the size limit (see ``size_limit``)."""
    out = Verdict(state=State.NO_DATA, tone="warn", headline=tr("Too large for the web", "Demasiado grande para la web"),
                  problems=(note,), levels=("serious",))
    return RunSummary(state="unknown", verdict=out, metric_name=run.main_metric.name)


def summarize(run, df: pd.DataFrame | None = None, state: RunState | None = None,
              test: float | None = None, now: float | None = None) -> RunSummary:
    """Summary of ``run``: from ``state`` (its events) when it has any, else from ``df``."""
    now = time.time() if now is None else now
    readable = state is not None and bool(state.run_start or state.epoch_ends)
    # A huge log must not hide a run whose events can be read.
    big = (state.too_large if state is not None else "") or (
        "" if readable or df is None else df.attrs.get("too_large", ""))
    if big:
        return _too_large_summary(run, big)
    meta = getattr(run, "meta", None)
    log_only = getattr(run, "events_path", None) is None
    finished = bool(meta and meta.log_finished)
    status = finished_log_state(run_state(run, now), log_only=log_only, finished_marker=finished)
    snap = snapshot(run, df, state, status, now)
    if snap.ended:
        status = settle_state(
            status, len(snap.epochs), snap.planned_epochs, snap.early_stopped,
            log_only=log_only, finished_marker=finished)
    if snap.metric_name != run.main_metric.name:
        test = None                     # the table fell back to F1: do not mix it with the test's
    snap.test_metric = test
    out = verdict(snap, now)
    has_metric = any(e.metric is not None for e in snap.epochs)
    return RunSummary(
        state=status, verdict=out, metric_name=snap.metric_name,
        best=out.best_metric if has_metric else None,
        best_epoch=out.best_epoch if has_metric else None,
        test=test, duration_s=_duration(snap), energy_kwh=energy_kwh(df),
        epochs_done=len(snap.epochs), planned_epochs=snap.planned_epochs,
        curve=tuple(e.metric for e in snap.epochs if e.metric is not None))
