"""What the sections of the Run page share: the run, its events state, its epoch table and the
inspection context of each data source (validation monitor or test predictions)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis.io import list_epochs
from src.web.dataset_view import inspect_dir_of
from src.web.events_reader import EventsFollower, RunState
from src.web.inspector_data import resolve_inspect_dir
from src.web.run_summary import RunSummary
from src.web.tabs.inspector._common import (
    InspectorCtx, load_groups_cached, load_monitor, load_test_cached,
)
from src.web.ui import helpers
from src.web.ui.context import DashboardContext

FOLLOWERS_KEY = "_live_followers"
VAL_SOURCE, TEST_SOURCE = "Validation", "Test"


def follow(run) -> RunState | None:
    """The events of ``run`` read up to now (each poll reads only what was appended)."""
    if run.events_path is None:
        return None
    followers = st.session_state.setdefault(FOLLOWERS_KEY, {})
    key = str(run.events_path)
    if key not in followers:
        followers[key] = EventsFollower(run.events_path)
    followers[key].poll()
    return followers[key].state


def test_preds_path(run) -> Path | None:
    """``test_preds_<ts>.npz`` of ``eval --save-predictions`` next to the run's log."""
    path = Path(run.log_path).parent / f"test_preds_{run.timestamp}.npz"
    return path if path.is_file() else None


def epoch_frame(run, state: RunState | None) -> pd.DataFrame:
    """The run's epoch table: from its events when it has any epoch (they are the freshest),
    else from the CSV or the log. Columns follow the CSV's names."""
    if state is not None and state.epoch_ends:
        df = pd.DataFrame(state.epoch_rows()).rename(columns={
            "epoch_time_s": "epoch_time", "val_f1_at_optimal_threshold": "f1_at_threshold"})
        return df
    return helpers._load_df(str(run.log_path),
                            str(run.epoch_csv_path) if run.epoch_csv_path else None)


def inspector_ctx(run, state: RunState | None, source: str = VAL_SOURCE) -> InspectorCtx:
    """Inspection context of the run for one data source (validation monitor or test)."""
    test = test_preds_path(run)
    if source == TEST_SOURCE and test is not None:
        pred = load_test_cached(test, helpers.ROOT)
        if pred is not None:
            return InspectorCtx.from_test(pred, test, state)
    inspect_dir = inspect_dir_of(run)
    if inspect_dir is None and state is not None:
        inspect_dir = resolve_inspect_dir(run.events_path, state.monitor_start, helpers.ROOT)
    monitor = load_monitor(inspect_dir)
    epochs = list_epochs(inspect_dir) if inspect_dir is not None else []
    start = (state.run_start if state else None) or {}
    return InspectorCtx(
        state=state, inspect_dir=inspect_dir, monitor=monitor, epochs=epochs,
        epoch=epochs[-1] if epochs else None,
        task=monitor.task if monitor else start.get("task") or "multilabel",
        classes=list(monitor.classes) if monitor else list(start.get("classes") or []),
        groups=load_groups_cached(inspect_dir, monitor))


@dataclass
class RunCtx:
    """The run on screen, with its live state, summary and epoch table."""

    dash: DashboardContext              # the legacy views read ``dash.run``
    run: object
    state: RunState | None
    summary: RunSummary
    frame: pd.DataFrame
    source: str = VAL_SOURCE
    _inspectors: dict = field(default_factory=dict, repr=False)

    def ic(self, source: str | None = None) -> InspectorCtx:
        """Inspection context of ``source`` (the page's current one by default), built once."""
        source = source or self.source
        if source not in self._inspectors:
            self._inspectors[source] = inspector_ctx(self.run, self.state, source)
        return self._inspectors[source]

    @property
    def has_test_preds(self) -> bool:
        return test_preds_path(self.run) is not None


def epoch_controls(c: InspectorCtx, run) -> None:
    """Which inspected epoch the per-epoch views show: the latest (following new ones) or a pick."""
    if c.is_test or not c.epochs:
        return
    if len(c.epochs) == 1:
        st.caption(f"Epoch {c.epochs[0]}, the only one inspected.")
        return
    a, b = st.columns([1, 4], vertical_alignment="center")
    if a.toggle("Latest epoch", value=True, key=f"insp_follow_{run.timestamp}"):
        b.caption(f"Epoch {c.epochs[-1]}, following new epochs.")
    else:
        c.epoch = b.select_slider("Epoch", c.epochs, value=c.epochs[-1],
                                  key=f"insp_epoch_{run.timestamp}")
