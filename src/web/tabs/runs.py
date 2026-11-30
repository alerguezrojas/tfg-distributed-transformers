"""Runs page: what is going on and what came out.

From the top: the runs in progress (state, verdict, progress and an Open button), the best test
result of each dataset, the filters and a table of every run with its verdict. Picking a row opens
that run on the Run page. Verdicts are cached per (file, mtime) in ``ui/run_data.py``.
"""
from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src.web import run_select
from src.web.events_reader import RUNNING
from src.web.run_status import run_state
from src.web.run_summary import RunSummary
from src.web.runs_table import dataset_title, run_title, table_rows
from src.web.ui import theme
from src.web.ui.context import DashboardContext
from src.web.ui.helpers import _load_test_aggregate
from src.web.ui.run_data import run_summaries, run_summary

REFRESH = "10s"
_FILTER_KEYS = {"dataset": "run_dataset_filter", "env": "run_env_filter",
                "model": "run_model_filter", "mode": "run_mode_filter"}
_DATASET = "Dataset"
_FILTER_LABELS = {"dataset": _DATASET, "env": "Environment", "model": "Model",
                  "mode": "Strategy"}
_SEARCH_KEY = "run_search"
_SMALL, _MEDIUM, _LARGE = "small", "medium", "large"
_COLUMN_WIDTHS = {"Run": _LARGE, _DATASET: _MEDIUM, "Env": _SMALL, "Status": _MEDIUM,
                  "Summary": _MEDIUM, "Metric": _SMALL, "Best val": _SMALL, "Test": _SMALL,
                  "Duration": _SMALL}
_TABLE_HEIGHT = 440
_ROW_HEIGHT = 35


def open_run(ctx: DashboardContext, run) -> None:
    """Makes ``run`` the active run and goes to the Run page."""
    st.session_state["run_label"] = run.label
    st.switch_page(ctx.pages["run"])


def _running_card(ctx: DashboardContext, run, s: RunSummary) -> None:
    with st.container(border=True):
        info, bar, action = st.columns([5, 4, 1], vertical_alignment="center")
        info.markdown(f"**{run_title(run)}**  \n{theme.status_html(s.state)} &nbsp; "
                      f"{s.verdict.headline}", unsafe_allow_html=True)
        if s.planned_epochs:
            bar.progress(s.progress or 0.0, text=f"{s.epochs_done} of {s.planned_epochs} epochs")
        if action.button("Open", key=f"open_{run.timestamp}"):
            open_run(ctx, run)


def _running_now(ctx: DashboardContext) -> None:
    running = [r for r in ctx.runs if run_state(r) == RUNNING]
    st.markdown("#### Running now")
    if not running:
        st.caption("No run in progress.")
        return
    for run in running:
        _running_card(ctx, run, run_summary(run))


def _best_tests(runs) -> None:
    """One line per dataset with its best held-out test result."""
    rows = run_select.best_test_by_dataset(runs, parse=lambda p: _load_test_aggregate(str(p)))
    if rows:
        st.caption("Best test result  \n" + "  \n".join(
            f"**{dataset_title(r['Dataset'])}** {r['Metric']} {r['Test']:.3f} ({r['Run']})"
            for r in rows))


def _filters(runs) -> list:
    """The filter row (dataset, environment, model, strategy, search) and the runs it keeps."""
    cols = st.columns([1.2, 1, 1.8, 1.2, 2])
    picked = {}
    for col, (field, key) in zip(cols, _FILTER_KEYS.items()):
        picked[field] = col.selectbox(
            _FILTER_LABELS[field], run_select.filter_options(runs, field), key=key,
            persist_state="session")
    query = cols[4].text_input("Search", key=_SEARCH_KEY, persist_state="session",
                               placeholder="Model, environment, date")
    shown = run_select.filter_runs_by(runs, query, **picked)
    st.caption(f"{len(shown)} of {len(runs)} runs")
    return shown


def table_key(shown: list) -> str:
    """Key of the table widget: it changes with the runs shown, so a filter drops the selection
    (row numbers refer to the rows on screen)."""
    return "runs_table_" + hashlib.md5("".join(r.timestamp for r in shown).encode()).hexdigest()[:8]


def _table(ctx: DashboardContext, shown: list) -> None:
    if not shown:
        st.info("No run matches the filters.")
        return
    summaries = run_summaries(shown)
    frame = pd.DataFrame(table_rows(shown, summaries))
    event = st.dataframe(
        frame.style.map(theme.style_status, subset=["Status"]), hide_index=True, width="stretch",
        height=min(_TABLE_HEIGHT, 38 + _ROW_HEIGHT * len(frame)),
        on_select="rerun", selection_mode="single-row", key=table_key(shown),
        column_config={name: st.column_config.TextColumn(name, width=width)
                       for name, width in _COLUMN_WIDTHS.items()})
    rows = event.selection.rows if event and event.selection else []
    if rows:
        open_run(ctx, shown[rows[0]])
    st.caption("Select a row to open the run.")


def render(ctx: DashboardContext) -> None:
    title, action = st.columns([6, 1], vertical_alignment="center")
    title.markdown("## Runs")
    if action.button("Launch a run", key="runs_launch"):
        st.switch_page(ctx.pages["launch"])
    if not ctx.runs:
        st.info("No runs found in `logs/`.")
        return
    armed = any(run_state(r) == RUNNING for r in ctx.runs)
    st.fragment(run_every=REFRESH if armed else None)(_running_now)(ctx)
    _best_tests(ctx.runs)
    _table(ctx, _filters(ctx.runs))
