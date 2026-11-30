"""Progress tab: loss and metric curves, pace (time per epoch and per batch) and system load."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.web.run_meta import has_values
from src.web.tabs.inspector import performance, system
from src.web.tabs.run.batch import _batch
from src.web.tabs.run.curves import _metric_curve
from src.web.tabs.run_view.context import RunCtx
from src.web.tabs.run_view.sections import View, draw_views
from src.web.ui import theme
from src.web.ui.charts import COLORS, _base_layout, _metric_fig, _show
from src.web.ui.helpers import _best_metric, _loss_label, _run_metric

TAB = "Progress"
_EPOCH_TIME = "epoch_time"


def _has_epochs(rc: RunCtx) -> bool:
    return not rc.frame.empty


def _has_pace(rc: RunCtx) -> bool:
    has_batches = rc.state is not None and bool(rc.state.batches)
    return has_values(rc.frame, _EPOCH_TIME) or has_batches or rc.run.batch_csv_path is not None


def _has_system(rc: RunCtx) -> bool:
    return rc.state is not None and bool(rc.state.systems)


def _test_line(fig: go.Figure, value: float | None) -> None:
    """The held-out test value as a dashed line across the metric chart."""
    if value is None:
        return
    fig.add_hline(y=value, line_dash="dash", line_color=theme.SPLIT_COLORS["test"],
                  annotation_text=f"Test {value:.3f}", annotation_position="bottom right")


def _curves(rc: RunCtx) -> None:
    df, run = rc.frame, rc.run
    metric = _run_metric(run, df)
    metric_fig = _metric_curve(df, metric, _best_metric(df, metric.column))
    _test_line(metric_fig, rc.summary.test)
    metric_fig.update_layout(height=340)
    left, right = st.columns(2)
    with left:
        _show(metric_fig, "run_metric")
    with right:
        _show(_metric_fig(df, "train_loss", "val_loss", f"Loss ({_loss_label(run)})", "Loss"),
              "run_loss")


def _pace(rc: RunCtx) -> None:
    df = rc.frame
    if has_values(df, _EPOCH_TIME):
        times = df[["epoch", _EPOCH_TIME]].dropna()
        fig = go.Figure(go.Bar(x=times["epoch"], y=times[_EPOCH_TIME], marker_color=COLORS[0]))
        fig.update_layout(**_base_layout(260, "Seconds per epoch"), xaxis_title="Epoch",
                          yaxis_title="Seconds")
        _show(fig, "run_epoch_time")
    if rc.state is not None and (rc.state.batches or rc.state.epoch_ends):
        performance.render(rc.ic())
    if rc.run.batch_csv_path is not None:
        _batch(rc.dash)
    else:
        st.caption("Per batch: needs --layers batch-monitor.")


def _system(rc: RunCtx) -> None:
    system.render(rc.ic())


VIEWS = [
    View("Curves", _curves, _has_epochs, "No epoch has finished yet."),
    View("Pace", _pace, _has_pace, "Needs an epoch time or --layers batch-monitor."),
    View("System", _system, _has_system,
         "Needs --trace with monitor.system_interval_s above 0."),
]


def render(rc: RunCtx) -> None:
    draw_views(rc, TAB, VIEWS)
