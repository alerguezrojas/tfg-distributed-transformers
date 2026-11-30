"""Run page: one run, from the verdict down to the details.

A searchable run selector heads the page. Below it comes the summary (state, verdict and four
figures, always visible) and one row of tabs: Progress, Errors, Inside the model and Details. Each
tab holds at most one segmented control over its views, and only the open tab is computed. While
the run is going, the summary and the open tab refresh on a timer (only that fragment re-runs).
"""
from __future__ import annotations

import time

import streamlit as st

from src.web.events_reader import RUNNING
from src.web.run_status import run_state
from src.web.run_summary import held_out_metric, summarize
from src.web.runs_table import comparison_line
from src.web.tabs.run_view import details, errors, inside, progress, summary
from src.web.tabs.run_view.context import RunCtx, epoch_frame, follow
from src.web.ui import helpers
from src.web.ui.context import DashboardContext
from src.web.ui.run_data import run_summaries

REFRESH = "5s"
TABS = {"Progress": progress.render, "Errors": errors.render,
        "Inside the model": inside.render, "Details": details.render}
_TAB_KEY = "run_tab"
_PICKER_KEY = "run_picker"


def _picked() -> None:
    st.session_state["run_label"] = st.session_state[_PICKER_KEY]


def _selector(ctx: DashboardContext) -> None:
    """Searchable run selector. ``run_label`` is the source of truth, shared with the other
    pages; the callback runs before the rerun, so the widget never overrides an outside change."""
    by_label = {r.label: r for r in ctx.runs}
    st.session_state[_PICKER_KEY] = ctx.run.label
    st.selectbox(
        "Run", list(by_label), key=_PICKER_KEY, on_change=_picked,
        format_func=lambda label: f"{label}  ({by_label[label].dataset}, {by_label[label].env})",
        help="Type to search by model, dataset, environment or date. The Runs page lists them all.")


def _context(ctx: DashboardContext) -> RunCtx:
    run = ctx.run
    state = follow(run)
    log_df = helpers._load_df(str(run.log_path),
                              str(run.epoch_csv_path) if run.epoch_csv_path else None)
    test = held_out_metric(run, lambda p: helpers._load_test_aggregate(str(p)))
    return RunCtx(dash=ctx, run=run, state=state,
                  summary=summarize(run, log_df, state, test, time.time()),
                  frame=epoch_frame(run, state))


def _body(ctx: DashboardContext, armed: bool) -> None:
    """Summary and open tab: the part that refreshes while the run is going."""
    rc = _context(ctx)
    if armed and not rc.summary.running:
        st.rerun(scope="app")           # it ended: one full rerun switches the timer off
    summaries = run_summaries(ctx.runs)
    summary.render(rc.summary, rc.state, comparison_line(rc.run, rc.summary, ctx.runs, summaries))
    tabs = st.tabs(list(TABS), key=_TAB_KEY, on_change="rerun")
    for tab, draw in zip(tabs, TABS.values()):
        if tab.open:
            with tab:
                draw(rc)


def render(ctx: DashboardContext) -> None:
    if not ctx.runs or ctx.run is None:
        st.info("No runs found in `logs/`. Train one and it appears here.")
        return
    _selector(ctx)
    armed = run_state(ctx.run) == RUNNING       # cheap: file times only
    st.fragment(run_every=REFRESH if armed else None)(_body)(ctx, armed)
